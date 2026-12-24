package main

import (
	"bytes"
	"errors"
	"log"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"testing"
	"time"

	cl "github.com/CyberChainXyz/go-opencl"
	stratum "github.com/CyberChainXyz/stratum-jsonrpc2-ws"
)

// Intel GPU first on the bus, then NVIDIA, then AMD.
func testDevices() []indexedDevice {
	return listDevices(&cl.OpenCLInfo{Platforms: []*cl.OpenCLPlatform{
		{Vendor: "NVIDIA Corporation", Devices: []*cl.OpenCLDevice{{Name: "nvidia", PCIInfo: cl.PCIBusInfo{Bus: 1}}}},
		{Vendor: "Advanced Micro Devices, Inc.", Devices: []*cl.OpenCLDevice{{Name: "amd", PCIInfo: cl.PCIBusInfo{Bus: 2}}}},
		{Vendor: "Intel(R) Corporation", Devices: []*cl.OpenCLDevice{{Name: "intel"}}},
	}})
}

func TestSelectDevices(t *testing.T) {
	tests := []struct {
		indices string
		all     bool
		want    []string
	}{
		{"", false, []string{"nvidia", "amd"}},
		{"", true, []string{"intel", "nvidia", "amd"}},
		// the same index means the same device with and without -all
		{"2", false, []string{"nvidia"}},
		{"2", true, []string{"nvidia"}},
		{"1", false, []string{"intel"}},
		{" 3, 2 ", false, []string{"nvidia", "amd"}},
	}
	for _, tt := range tests {
		selected, err := selectDevices(testDevices(), tt.indices, tt.all)
		if err != nil {
			t.Errorf("%q all=%v: %v", tt.indices, tt.all, err)
			continue
		}
		var names []string
		for _, d := range selected {
			names = append(names, d.Name)
		}
		if !reflect.DeepEqual(names, tt.want) {
			t.Errorf("%q all=%v: got %v, want %v", tt.indices, tt.all, names, tt.want)
		}
	}
}

func TestSelectDevicesInvalid(t *testing.T) {
	for _, indices := range []string{"0", "-1", "4", "abc", "1;3", "1,x", "1,", ","} {
		if selected, err := selectDevices(testDevices(), indices, false); err == nil {
			t.Errorf("%q: expected an error, got %d device(s)", indices, len(selected))
		}
	}
}

func TestDefaultDevicesMacOS(t *testing.T) {
	const cpu = 1 << 1 // CL_DEVICE_TYPE_CPU
	devices := listDevices(&cl.OpenCLInfo{Platforms: []*cl.OpenCLPlatform{{Vendor: "Apple", Devices: []*cl.OpenCLDevice{
		{Name: "intel cpu", Vendor: "Intel", Device_type: cpu},
		{Name: "intel gpu", Vendor: "Intel Inc.", Device_type: deviceTypeGPU},
		{Name: "amd gpu", Vendor: "AMD", Device_type: deviceTypeGPU},
		{Name: "apple gpu", Vendor: "Apple", Device_type: deviceTypeGPU},
	}}}})
	want := map[string]bool{"amd gpu": true, "apple gpu": true}
	for _, d := range devices {
		if d.isDefault != want[d.Name] {
			t.Errorf("%s: isDefault is %v", d.Name, d.isDefault)
		}
	}
}

func TestConnectPoolRetries(t *testing.T) {
	calls := 0
	pool := connectPool(func() (stratum.PoolIntf, error) {
		calls++
		if calls < 3 {
			return nil, errors.New("connection refused")
		}
		return stratum.NewFakeFool(), nil
	}, time.Millisecond)
	if calls != 3 || pool == nil {
		t.Errorf("got pool %v after %d calls", pool, calls)
	}
}

func TestCheckPoolUrl(t *testing.T) {
	ipc := filepath.Join(t.TempDir(), "node.ipc")
	if err := os.WriteFile(ipc, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	for poolUrl, ok := range map[string]bool{
		"ws://127.0.0.1:8546":    true,
		"wss://pool.example:443": true,
		"http://127.0.0.1:8545":  false,
		"127.0.0.1:8546":         false,
		"pool.example":           false,
		"ws://":                  false,
		ipc:                      true,
	} {
		if err := checkPoolUrl(poolUrl); (err == nil) != ok {
			t.Errorf("%q: %v", poolUrl, err)
		}
	}
}

func TestBatchTime(t *testing.T) {
	miner := &Miner{}
	if d := miner.batchTime(); d != 0 {
		t.Errorf("idle miner: %v", d)
	}
	start := time.Now().Add(-2 * hangTimeout)
	miner.batchStart.Store(&start)
	if d := miner.batchTime(); d <= hangTimeout {
		t.Errorf("hanging miner: %v", d)
	}
}

func TestCheckIntensity(t *testing.T) {
	for _, v := range []float64{0, -1, math.NaN(), math.Inf(1), math.Inf(-1)} {
		if checkIntensity(v) == nil {
			t.Errorf("%v: expected an error", v)
		}
	}
	for _, v := range []float64{0.01, 1, 30} {
		if err := checkIntensity(v); err != nil {
			t.Error(err)
		}
	}
}

func TestNonceInRange(t *testing.T) {
	tests := []struct {
		bits         int
		start, count uint64
		want         bool
	}{
		{0, 0, 100, true},
		{0, math.MaxUint64 - 99, 100, true},
		{0, math.MaxUint64 - 98, 100, false},
		{16, 1<<48 - 100, 100, true},
		{16, 1<<48 - 99, 100, false},
		{40, 1<<24 - 100, 100, true},
		{40, 1<<24 - 99, 100, false},
		{40, 1 << 24, 100, false},
	}
	for _, tt := range tests {
		job := &stratum.Job{ExtraNonceSizeBits: tt.bits}
		if got := nonceInRange(job, tt.start, tt.count); got != tt.want {
			t.Errorf("%d bits, %d nonces from %#x: got %v", tt.bits, tt.count, tt.start, got)
		}
	}
}

// The HiveOS package takes the last hash rate of each device from the log, so a
// device that does not work must log 0.
func TestLogStatus(t *testing.T) {
	working, stopped, hanging := &Miner{index: 1}, &Miner{index: 2}, &Miner{index: 3}
	for _, miner := range []*Miner{working, stopped, hanging} {
		miner.hashRate.Store(12345)
	}
	stopped.stopped.Store(true)
	start := time.Now().Add(-2 * hangTimeout)
	hanging.batchStart.Store(&start)

	var out bytes.Buffer
	log.SetOutput(&out)
	defer log.SetOutput(os.Stderr)
	if running := logStatus([]*Miner{working, stopped, hanging}); running != 2 {
		t.Errorf("%d running, want 2", running)
	}

	// the expression of h-stats.sh
	rates := map[string]string{}
	for _, m := range regexp.MustCompile(`Device \[([0-9]+)\] hashRate: ([0-9.]+)kH`).FindAllStringSubmatch(out.String(), -1) {
		rates[m[1]] = m[2]
	}
	want := map[string]string{"1": "12.345", "2": "0.000", "3": "0.000"}
	if !reflect.DeepEqual(rates, want) {
		t.Errorf("got %v, want %v", rates, want)
	}
}

func TestCheckWorkGroupSizes(t *testing.T) {
	sizes := func(cn00, cn1, cn2 uint64) func(string) (uint64, error) {
		return func(name string) (uint64, error) {
			return map[string]uint64{"cn00_cn_gpu": cn00, "cn1_cn_gpu": cn1, "cn2": cn2}[name], nil
		}
	}
	for _, c := range []struct {
		workSize       int
		cn00, cn1, cn2 uint64
		ok             bool
	}{
		{8, 256, 256, 256, true},
		{8, 64, 128, 64, true}, // some drivers report just what the kernel requires
		{4, 64, 64, 64, true},
		{8, 1, 1, 1, false}, // CPU on macOS
		{8, 32, 128, 64, false},
		{8, 64, 64, 64, false},
		{8, 64, 128, 32, false},
	} {
		err := checkWorkGroupSizes(c.workSize, sizes(c.cn00, c.cn1, c.cn2))
		if (err == nil) != c.ok || err != nil && !errors.Is(err, errWorkGroupSize) {
			t.Errorf("%+v: got %v", c, err)
		}
	}
}
