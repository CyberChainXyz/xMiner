package main

import (
	_ "embed"
	"flag"
	"fmt"
	"log"
	"math"
	"net/url"
	"os"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	cl "github.com/CyberChainXyz/go-opencl"
	stratum "github.com/CyberChainXyz/stratum-jsonrpc2-ws"
)

//go:embed fphash.cl
var fphashClCode string

const ITERATIONS = 768
const MEMORY = 32 * 1024
const MASK = ((MEMORY - 1) >> 6) << 6
const NonceLen = 4

var showInfo bool
var mock bool
var all bool
var poolUrl string
var user string
var pass string
var proxy string
var intensity float64
var deviceIndices string
var busyWait bool

func init() {
	flag.BoolVar(&showInfo, "info", false, "Show all OpenCL device informations and exit.")
	flag.BoolVar(&mock, "mock", false, "Run performance testing.")
	flag.BoolVar(&all, "all", false, "Use all OpenCL devices, otherwise only AMD, NVIDIA and Apple GPUs.")
	flag.StringVar(&poolUrl, "pool", "ws://127.0.0.1:8546", "pool url")
	flag.StringVar(&user, "user", "", "username for pool")
	flag.StringVar(&pass, "pass", "", "password for pool")
	flag.StringVar(&proxy, "proxy", "", "http/socks5 proxy used for the pool connection (e.g. http://127.0.0.1:1080).")
	flag.Float64Var(&intensity, "intensity", 1, "Miner intensity factor")
	flag.StringVar(&deviceIndices, "devices", "", "Comma-separated list of device indices to use (e.g., '1,3,4'), as shown by -info -all. Empty means all AMD, NVIDIA and Apple GPUs, or all devices with -all.")
	flag.BoolVar(&busyWait, "busy-wait", false, "Wait for the GPU with the blocking call of the driver, which often uses a whole CPU core per device. Try it if the hash rate is lower without.")
	flag.StringVar(&deviceIndices, "d", "", "Short for devices")
}

// sortDevicesByPCIInfo sorts devices by Domain, Bus, Device, and Function
func sortDevicesByPCIInfo(devices []*cl.OpenCLDevice) {
	sort.SliceStable(devices, func(i, j int) bool {
		a := devices[i].PCIInfo
		b := devices[j].PCIInfo

		// Compare Domain
		if a.Domain != b.Domain {
			return a.Domain < b.Domain
		}
		// Compare Bus
		if a.Bus != b.Bus {
			return a.Bus < b.Bus
		}
		// Compare Device
		if a.Device != b.Device {
			return a.Device < b.Device
		}
		// Compare Function
		return a.Function < b.Function
	})
}

// indexedDevice is a device with its 1-based index in the full device list.
// The index is the same whether or not -all is set, so the numbers printed by
// -info can always be passed to -devices.
type indexedDevice struct {
	index int
	*cl.OpenCLDevice
	isDefault bool // used when -all is not set
}

const deviceTypeGPU = 1 << 2 // CL_DEVICE_TYPE_GPU

// isDefaultDevice reports whether a device is used when -all is not set: the
// devices of the AMD and NVIDIA platforms and, as macOS has a single "Apple"
// platform for all vendors, the AMD, NVIDIA and Apple GPUs of that one.
func isDefaultDevice(p *cl.OpenCLPlatform, d *cl.OpenCLDevice) bool {
	if strings.Contains(p.Vendor, "Advanced Micro Devices") || strings.Contains(p.Vendor, "NVIDIA") {
		return true
	}
	return p.Vendor == "Apple" && d.Device_type&deviceTypeGPU != 0 &&
		(strings.Contains(d.Vendor, "AMD") || strings.Contains(d.Vendor, "NVIDIA") || strings.Contains(d.Vendor, "Apple"))
}

// listDevices returns every available device, sorted by PCI info.
func listDevices(info *cl.OpenCLInfo) []indexedDevice {
	var devices []*cl.OpenCLDevice
	isDefault := make(map[*cl.OpenCLDevice]bool)
	for _, p := range info.Platforms {
		for _, d := range p.Devices {
			devices = append(devices, d)
			isDefault[d] = isDefaultDevice(p, d)
		}
	}
	sortDevicesByPCIInfo(devices)

	indexed := make([]indexedDevice, len(devices))
	for i, d := range devices {
		indexed[i] = indexedDevice{index: i + 1, OpenCLDevice: d, isDefault: isDefault[d]}
	}
	return indexed
}

// parseDeviceIndices parses a comma-separated list of 1-based device indices.
// An empty string returns an empty map, anything invalid is an error.
func parseDeviceIndices(indices string, deviceCount int) (map[int]bool, error) {
	selected := make(map[int]bool)
	if strings.TrimSpace(indices) == "" {
		return selected, nil
	}

	for _, p := range strings.Split(indices, ",") {
		idx, err := strconv.Atoi(strings.TrimSpace(p))
		if err != nil {
			return nil, fmt.Errorf("invalid device index %q in %q", p, indices)
		}
		if idx < 1 || idx > deviceCount {
			return nil, fmt.Errorf("device index %d out of range, %d device(s) available and indices start at 1", idx, deviceCount)
		}
		selected[idx] = true
	}
	return selected, nil
}

// selectDevices picks the devices to use: the ones listed in indices if any,
// otherwise all devices (useAll) or only the default ones.
func selectDevices(devices []indexedDevice, indices string, useAll bool) ([]indexedDevice, error) {
	wanted, err := parseDeviceIndices(indices, len(devices))
	if err != nil {
		return nil, err
	}
	var selected []indexedDevice
	for _, d := range devices {
		if len(wanted) > 0 {
			if wanted[d.index] {
				selected = append(selected, d)
			} else {
				log.Printf("Device [%d] %s: Not selected", d.index, d.Name)
			}
		} else if useAll || d.isDefault {
			selected = append(selected, d)
		}
	}
	return selected, nil
}

// connectPool calls connect until it succeeds.
func connectPool(connect func() (stratum.PoolIntf, error), retryDelay time.Duration) stratum.PoolIntf {
	for {
		pool, err := connect()
		if err == nil {
			return pool
		}
		log.Printf("newPool Err: %v, retry in %v\n", err, retryDelay)
		time.Sleep(retryDelay)
	}
}

// checkPoolUrl rejects the urls that can never work, so they are not retried.
// The path of the IPC socket of a local node is accepted too.
func checkPoolUrl(poolUrl string) error {
	if _, err := os.Stat(poolUrl); err == nil {
		return nil
	}
	u, err := url.Parse(poolUrl)
	if err != nil {
		return err
	}
	if (u.Scheme != "ws" && u.Scheme != "wss") || u.Host == "" {
		return fmt.Errorf("%q is not a ws:// or wss:// url", poolUrl)
	}
	return nil
}

// initTimeout is how long to wait for devices that still initialize when no
// other device works.
const initTimeout = 5 * time.Minute

// startMiners starts a miner on every device and sends it to the returned
// channel, or nil if the device can not be initialized. The devices are
// initialized in parallel because the kernels take seconds to compile. The
// caller does not have to wait for all: a driver may hang.
func startMiners(devices []indexedDevice, intensity float64, pool stratum.PoolIntf) <-chan *Miner {
	started := make(chan *Miner, len(devices))
	slots := make(chan struct{}, runtime.NumCPU())
	for _, device := range devices {
		go func(device indexedDevice) {
			slots <- struct{}{}
			defer func() { <-slots }()

			miner, err := newMiner(device.index, device.OpenCLDevice, intensity)
			if err != nil {
				log.Printf("Device [%d] %s: Initialized failed, skipped - %v\n", device.index, device.Name, err)
				started <- nil
				return
			}
			log.Printf("Device [%d] %s: Initialized (maxThreads: %d, workSize: %d)\n",
				miner.index, miner.device.Name, miner.maxThreads, miner.workSize)
			go miner.run(pool)
			started <- miner
		}(device)
	}
	return started
}

// checkIntensity rejects zero, negative, infinite and NaN values.
func checkIntensity(intensity float64) error {
	if !(intensity > 0) || math.IsInf(intensity, 0) {
		return fmt.Errorf("%v is not a positive number", intensity)
	}
	return nil
}

// logStatus logs the hash rate of all miners and returns how many still run.
// Every device gets a "Device [N] hashRate: XkH" line, 0 if it does not work:
// the HiveOS package reads the last one of each device from the log.
func logStatus(miners []*Miner) (running int) {
	for _, miner := range miners {
		hashRate := miner.hashRate.Load()
		if miner.stopped.Load() {
			hashRate = 0
			log.Printf("Device [%d] stopped because of an error", miner.index)
		} else {
			running++
			if d := miner.batchTime(); d > hangTimeout {
				hashRate = 0
				log.Printf("Device [%d] no result for %v, the GPU or its driver may hang", miner.index, d.Round(time.Second))
			}
		}
		log.Printf("Device [%d] hashRate: %.3fkH", miner.index, float64(hashRate)/1000)
	}
	return running
}

func main() {
	flag.Parse()

	// Apply proxy settings before any network connections are created.
	if proxy != "" {
		_ = os.Setenv("HTTP_PROXY", proxy)
		_ = os.Setenv("HTTPS_PROXY", proxy)
		_ = os.Setenv("http_proxy", proxy)
		_ = os.Setenv("https_proxy", proxy)
	}

	// get all OpenCL devices
	info, err := cl.Info()
	if err != nil {
		log.Printf("OpenCL err: %v, check that the GPU driver with OpenCL support is installed\n", err)
	}
	devices := listDevices(info)

	// Show all OpenCL device informations and exit
	if showInfo {
		fmt.Println("Available OpenCL devices:")
		for _, d := range devices {
			if all || d.isDefault {
				fmt.Printf("[%d] %s (Vendor: %s)\n", d.index, d.Name, d.Vendor)
			}
		}
		os.Exit(0)
	}

	if err := checkIntensity(intensity); err != nil {
		log.Fatalln("Invalid -intensity:", err)
	}

	selectedDevices, err := selectDevices(devices, deviceIndices, all)
	if err != nil {
		log.Fatalln("Invalid -devices:", err)
	}

	if len(selectedDevices) == 0 {
		log.Fatalln("No OpenCL devices for mining")
	}

	var pool stratum.PoolIntf
	if mock {
		pool = stratum.NewFakeFool()
	} else {
		if err := checkPoolUrl(poolUrl); err != nil {
			log.Fatalln("Invalid -pool:", err)
		}
		pool = connectPool(func() (stratum.PoolIntf, error) {
			return stratum.NewPool(poolUrl, user, pass, "xMiner")
		}, 5*time.Second)
	}

	log.Printf("Pool connected: %s\n", pool.Url())

	startTime := time.Now()
	started := startMiners(selectedDevices, intensity, pool)
	initializing := len(selectedDevices)
	var miners []*Miner

	// show miners hashRate
	hashRateTick := time.Tick(time.Second * 10)
	for {
		select {
		case miner := <-started:
			initializing--
			if miner != nil {
				miners = append(miners, miner)
				sort.Slice(miners, func(i, j int) bool { return miners[i].index < miners[j].index })
			} else if initializing == 0 && len(miners) == 0 {
				log.Fatalln("No device could be initialized")
			}
		case <-hashRateTick:
			running := logStatus(miners)
			if initializing > 0 {
				log.Printf("%d device(s) still initializing", initializing)
			}
			if running == 0 && (initializing == 0 || time.Since(startTime) > initTimeout) {
				log.Fatalln("No device works, exit")
			}
		}
	}
}
