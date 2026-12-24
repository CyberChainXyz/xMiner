//go:build amd64

// amd64 only: the CPU reference implementation is built with x86 compiler flags.

package main

import (
	"encoding/binary"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	fphash "github.com/CyberChainXyz/fphash-go"
	cl "github.com/CyberChainXyz/go-opencl"
	stratum "github.com/CyberChainXyz/stratum-jsonrpc2-ws"
)

// forEachDevice runs f with a small miner on every OpenCL device.
func forEachDevice(t *testing.T, f func(t *testing.T, miner *Miner)) {
	info, _ := cl.Info()
	devices := listDevices(info)
	if len(devices) == 0 {
		t.Skip("no OpenCL device")
	}
	for _, d := range devices {
		t.Run(d.Name, func(t *testing.T) {
			// about 512 threads whatever the device is
			miner, err := newMiner(d.index, d.OpenCLDevice, 512/float64(d.Max_compute_units*6*8))
			if errors.Is(err, errWorkGroupSize) {
				t.Skip(err)
			}
			if err != nil {
				t.Fatal(err)
			}
			f(t, miner)
		})
	}
}

func cpuHash(input []byte, nonce uint64) uint64 {
	in := append([]byte{}, input...)
	binary.BigEndian.PutUint64(in[64:], nonce)
	hash := fphash.Hash(in)
	return binary.BigEndian.Uint64(hash[:8])
}

// The GPU must find exactly the nonces the CPU reference finds.
func TestKernelMatchesCPU(t *testing.T) {
	forEachDevice(t, func(t *testing.T, miner *Miner) {
		defer miner.free()
		input := make([]byte, 72)
		for i := 0; i < 64; i++ {
			input[i] = byte(i*7 + 3)
		}
		const extraNonce = uint64(0xe49f) << 48
		const target = uint64(1) << 61 // 1/8 of the nonces
		if err := miner.setJob(input, target, extraNonce); err != nil {
			t.Fatal(err)
		}
		// Including start nonces across and above 32 bits.
		for _, start := range []uint64{0, 12345, 1<<32 - 100, 1 << 32, 3<<40 + 7} {
			want := make(map[uint32]bool)
			for i := uint64(0); i < miner.maxThreads; i++ {
				if cpuHash(input, extraNonce+start+i) <= target {
					want[uint32(i)] = true
				}
			}
			if len(want) == 0 || len(want) >= 0xFF {
				t.Fatalf("%d expected solutions, the test needs 1 to 254", len(want))
			}
			got, err := miner.runJob(start)
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != len(want) {
				t.Errorf("start %d: GPU found %d solutions, CPU %d", start, len(got), len(want))
			}
			for _, n := range got {
				if !want[n] {
					t.Errorf("start %d: wrong or duplicate GPU solution %d", start, n)
				}
				delete(want, n)
			}
		}
	})
}

// testPool is a pool whose job can be replaced by the test.
type testPool struct {
	job     atomic.Pointer[stratum.Job]
	offline atomic.Bool
	// If set, called by LastJob, so in the goroutine of the miner.
	hook atomic.Pointer[func()]

	mu        sync.Mutex
	submitted []uint64
}

func (p *testPool) IsFake() bool { return false }
func (p *testPool) Url() string  { return "testPool" }
func (p *testPool) Connected() bool {
	return !p.offline.Load()
}
func (p *testPool) LastJob() *stratum.Job {
	if hook := p.hook.Load(); hook != nil {
		(*hook)()
	}
	return p.job.Load()
}
func (p *testPool) SubmitJobWork(job *stratum.Job, nonce uint64) (bool, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.submitted = append(p.submitted, nonce)
	return true, nil
}

func (p *testPool) hasNonceWithPrefix(prefix uint64) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, n := range p.submitted {
		if n>>48 == prefix {
			return true
		}
	}
	return false
}

func testJob(extraNonce uint64, received time.Time) *stratum.Job {
	job := stratum.NewFakeFool().LastJob()
	job.PowHash = make([]byte, 32)
	job.Target = 1 << 58
	job.ExtraNonce = extraNonce << 48
	job.ReceiveTime = received
	return job
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	for deadline := time.Now().Add(30 * time.Second); time.Now().Before(deadline); time.Sleep(20 * time.Millisecond) {
		if cond() {
			return
		}
	}
	t.Fatalf("timeout: %s", what)
}

// run() must follow an extraNonce change under the same JobId, keep mining an
// old job, pause while the pool is offline, and report when it stops.
func TestRunJobChanges(t *testing.T) {
	forEachDevice(t, func(t *testing.T, miner *Miner) {
		miner.restartDelay = time.Millisecond
		miner.offlineLimit = 500 * time.Millisecond
		pool := &testPool{}
		pool.job.Store(testJob(0xaaaa, time.Now()))
		go miner.run(pool)
		waitFor(t, "solution for the first extraNonce", func() bool { return pool.hasNonceWithPrefix(0xaaaa) })
		waitFor(t, "hash rate", func() bool { return miner.hashRate.Load() > 0 })

		pool.job.Store(testJob(0xbbbb, time.Now()))
		waitFor(t, "solution for the new extraNonce", func() bool { return pool.hasNonceWithPrefix(0xbbbb) })

		// An old job is still valid while the pool is connected.
		pool.job.Store(testJob(0xeeee, time.Now().Add(-time.Hour)))
		waitFor(t, "solution for an old job", func() bool { return pool.hasNonceWithPrefix(0xeeee) })
		time.Sleep(2 * miner.offlineLimit)
		if miner.hashRate.Load() == 0 {
			t.Error("paused although the pool is connected")
		}

		pool.offline.Store(true)
		waitFor(t, "hash rate 0 while the pool is offline", func() bool { return miner.hashRate.Load() == 0 })
		pool.offline.Store(false)
		waitFor(t, "hash rate after the pause", func() bool { return miner.hashRate.Load() > 0 })

		// An unusable input buffer makes the next setJob fail. Once: the
		// device is initialized again.
		broken := false
		breakOnce := func() {
			if !broken {
				broken = true
				miner.input_buf = &cl.Buffer{}
			}
		}
		pool.job.Store(testJob(0xcccc, time.Now()))
		pool.hook.Store(&breakOnce)
		waitFor(t, "solution after a restart", func() bool { return pool.hasNonceWithPrefix(0xcccc) })
		if miner.stopped.Load() {
			t.Error("stopped after a single error")
		}

		// Always: the device is given up.
		breakAlways := func() { miner.input_buf = &cl.Buffer{} }
		pool.hook.Store(&breakAlways)
		pool.job.Store(testJob(0xdddd, time.Now()))
		waitFor(t, "stopped after an error", miner.stopped.Load)
		if r := miner.hashRate.Load(); r != 0 {
			t.Errorf("hash rate of a stopped miner is %d", r)
		}
		miner.free()
	})
}

// A miner must not use the nonces of other miners when its own are used up.
func TestNoncesUsedUp(t *testing.T) {
	forEachDevice(t, func(t *testing.T, miner *Miner) {
		job := testJob(0xaaaa, time.Now())
		job.GetNonce(1<<48 - 3*miner.maxThreads) // 3 batches left
		pool := &testPool{}
		pool.job.Store(job)
		go miner.run(pool)
		// the 4th batch is the one out of range
		waitFor(t, "end of the nonces", func() bool { return job.GetNonce(0) > 1<<48 })
		time.Sleep(300 * time.Millisecond)
		if pool.hasNonceWithPrefix(0xaaab) {
			t.Error("submitted a nonce of another miner")
		}

		pool.job.Store(testJob(0xbbbb, time.Now()))
		waitFor(t, "solution for the next job", func() bool { return pool.hasNonceWithPrefix(0xbbbb) })
	})
}

// A device that fails to initialize must not prevent the others from mining.
func TestStartMinersSkipsBrokenDevice(t *testing.T) {
	info, _ := cl.Info()
	var good indexedDevice
	for _, d := range listDevices(info) {
		if miner, err := newMiner(d.index, d.OpenCLDevice, 0.1); err == nil {
			miner.free()
			good = d
			break
		}
	}
	if good.OpenCLDevice == nil {
		t.Skip("no OpenCL device that can mine")
	}
	broken := indexedDevice{index: 9, OpenCLDevice: &cl.OpenCLDevice{Name: "broken"}}
	pool := &testPool{} // no job, the miner only waits
	started := startMiners([]indexedDevice{broken, good}, 0.1, pool)
	var miners []*Miner
	for i := 0; i < 2; i++ {
		if miner := <-started; miner != nil {
			miners = append(miners, miner)
		}
	}
	if len(miners) != 1 || miners[0].index != good.index {
		t.Fatalf("got %d miner(s), want only device %d", len(miners), good.index)
	}
}
