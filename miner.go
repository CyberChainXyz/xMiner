package main

import (
	"bytes"
	"errors"
	"fmt"
	cl "github.com/CyberChainXyz/go-opencl"
	stratum "github.com/CyberChainXyz/stratum-jsonrpc2-ws"
	"log"
	"sync/atomic"
	"time"
)

// hangTimeout is how long a batch may run before the device is reported as
// hanging. A batch normally takes from milliseconds to a few seconds.
const hangTimeout = time.Minute

// A device that returns an error is initialized again, at most maxRestarts
// times in a row. A device that worked for restartResetTime starts over with
// the full number of restarts.
const maxRestarts = 3
const restartResetTime = 10 * time.Minute

type Miner struct {
	index           int
	device          *cl.OpenCLDevice
	runner          *cl.OpenCLRunner
	input_buf       *cl.Buffer
	output_buf      *cl.Buffer
	scratchpads_buf *cl.Buffer
	states_buf      *cl.Buffer
	compMode        int
	unroll          int
	workSize        int
	maxThreads      uint64
	extraNonce      uint64 // of the current job
	lostWarned      bool   // the lost solutions of the current job were reported

	waiter       batchWaiter
	intensity    float64
	restartDelay time.Duration
	offlineLimit time.Duration // pause when the pool is not connected for longer

	hashLoopNum   uint64
	hashLastStamp uint64
	hashRate      atomic.Uint64
	batchStart    atomic.Pointer[time.Time] // nil when no batch is running
	stopped       atomic.Bool               // set when run() gave up because of an error
}

func newMiner(index int, device *cl.OpenCLDevice, intensity float64) (*Miner, error) {
	miner := &Miner{index: index, device: device, intensity: intensity, restartDelay: 10 * time.Second, offlineLimit: 5 * time.Minute}
	err := miner.init(intensity)
	if err != nil {
		miner.free()
		return nil, err
	}
	return miner, nil
}

func (miner *Miner) free() {
	if miner.runner != nil {
		miner.runner.Free()
		miner.runner = nil
	}
}

// batchTime returns for how long the current batch is running, 0 if there is none.
func (miner *Miner) batchTime() time.Duration {
	start := miner.batchStart.Load()
	if start == nil {
		return 0
	}
	return time.Since(*start)
}

// errWorkGroupSize means that a device can not run the kernels.
var errWorkGroupSize = errors.New("work group size not supported")

// checkWorkGroupSizes compares the work groups runJob uses with the largest the
// device supports for each kernel. This limit can be below the one of the
// device, for example for CPUs on macOS.
func checkWorkGroupSizes(workSize int, supported func(kernelName string) (uint64, error)) error {
	for _, kernel := range []struct {
		name string
		size uint64
	}{
		{"cn00_cn_gpu", 64},
		{"cn1_cn_gpu", uint64(workSize) * 16},
		{"cn2", uint64(workSize) * 8},
	} {
		size, err := supported(kernel.name)
		if err != nil {
			return fmt.Errorf("KernelWorkGroupSize %s err: %v", kernel.name, err)
		}
		if size < kernel.size {
			return fmt.Errorf("%w: kernel %s needs %d, the device supports %d", errWorkGroupSize, kernel.name, kernel.size, size)
		}
	}
	return nil
}

func (miner *Miner) init(intensity float64) error {
	device := miner.device
	if device.Max_work_group_size < 16 {
		return fmt.Errorf("max work group size is %d, at least 16 is needed", device.Max_work_group_size)
	}
	threads := float64(device.Max_compute_units*6*8) * intensity
	if threads*MEMORY > float64(device.Global_mem_size) {
		return fmt.Errorf("intensity %v is too high: it needs %.0f MiB, the device has %d MiB", intensity, threads*MEMORY/(1<<20), device.Global_mem_size>>20)
	}
	runner, err := device.InitRunner()
	if err != nil {
		return fmt.Errorf("InitRunner err: %s, %v", device.Name, err)
	}

	miner.runner = runner
	miner.waiter = batchWaiter{}

	// kernel constants
	miner.compMode = 1
	miner.unroll = 1
	miner.workSize = min(int(device.Max_work_group_size)/16, 8)
	miner.maxThreads = uint64(threads)
	if miner.maxThreads <= 0 {
		miner.maxThreads = 100
	}
	miner.maxThreads = (((miner.maxThreads + uint64(miner.workSize)) - 1) / uint64(miner.workSize)) * uint64(miner.workSize)

	// CompileKernels
	codes := []string{fphashClCode}
	kernelNameList := []string{"cn0_cn_gpu", "cn00_cn_gpu", "cn1_cn_gpu", "cn2"}
	options := fmt.Sprintf("-DITERATIONS=%d"+" -DMASK=%dU"+" -DWORKSIZE=%dU"+" -DCOMP_MODE=%d"+" -DMEMORY=%dLU"+" -DCN_UNROLL=%d"+" -cl-fp32-correctly-rounded-divide-sqrt", ITERATIONS, MASK, miner.workSize, miner.compMode, MEMORY, miner.unroll)

	err = runner.CompileKernels(codes, kernelNameList, options)
	if err != nil {
		return fmt.Errorf("CompileKernels err: %s, %v", device.Name, err)
	}

	if err := checkWorkGroupSizes(miner.workSize, runner.KernelWorkGroupSize); err != nil {
		return err
	}

	// create buffers
	g_thd := miner.maxThreads
	var scratchPadSize uint64 = MEMORY
	miner.input_buf, err = runner.CreateEmptyBuffer(cl.READ_ONLY, 128)
	if err != nil {
		return fmt.Errorf("CreateBuffer input_buf err: %s, %v", device.Name, err)
	}
	miner.scratchpads_buf, err = runner.CreateEmptyBuffer(cl.READ_WRITE, int(scratchPadSize*g_thd))
	if err != nil {
		return fmt.Errorf("CreateBuffer scratchpads_buf err: %s, %v", device.Name, err)
	}
	miner.states_buf, err = runner.CreateEmptyBuffer(cl.READ_WRITE, int(200*g_thd))
	if err != nil {
		return fmt.Errorf("CreateBuffer states_buf err: %s, %v", device.Name, err)
	}
	miner.output_buf, err = runner.CreateEmptyBuffer(cl.READ_WRITE, NonceLen*0x100)
	if err != nil {
		return fmt.Errorf("CreateBuffer output_buf err: %s, %v", device.Name, err)
	}
	return nil
}

func (miner *Miner) updateStats() {
	miner.hashLoopNum += 1

	now := uint64(time.Now().UnixMilli())
	timeDiff := now - miner.hashLastStamp
	if timeDiff < 1000 {
		return
	}

	hashRate := miner.maxThreads * miner.hashLoopNum * 1000 / timeDiff
	lastHashRate := miner.hashRate.Load()
	if lastHashRate == 0 {
		miner.hashRate.Store(hashRate)
		miner.hashLastStamp = now
		miner.hashLoopNum = 0
		return
	}

	averagingBias := uint64(1)
	miner.hashRate.Store((lastHashRate*(10-averagingBias) + hashRate*averagingBias) / 10)
	miner.hashLastStamp = now
	miner.hashLoopNum = 0

}

// resetStats clears the hash rate, so an idle or stopped miner reports 0 and
// the idle time is not counted when mining starts again.
func (miner *Miner) resetStats() {
	miner.hashRate.Store(0)
	miner.hashLastStamp = uint64(time.Now().UnixMilli())
	miner.hashLoopNum = 0
}

// sameJob reports whether two jobs describe the same work. The JobId alone is
// not enough: a pool may assign a new extraNonce or target to the same job,
// for example after a resubscription.
func sameJob(a, b *stratum.Job) bool {
	return a.JobId == b.JobId &&
		a.ExtraNonce == b.ExtraNonce &&
		a.Target == b.Target &&
		bytes.Equal(a.PowHash, b.PowHash) &&
		bytes.Equal(a.SeedHash, b.SeedHash)
}

// nonceInRange reports whether the count nonces from startNonce on fit in the
// bits that the extraNonce leaves to this miner. The nonces after that belong
// to other miners of the pool.
func nonceInRange(job *stratum.Job, startNonce uint64, count uint64) bool {
	last := startNonce + count - 1
	if last < startNonce {
		return false
	}
	return job.ExtraNonceSizeBits <= 0 || last>>(64-job.ExtraNonceSizeBits) == 0
}

// run mines until the device fails too many times in a row.
func (miner *Miner) run(pool stratum.PoolIntf) {
	defer miner.stopped.Store(true)

	restarts := 0
	for {
		start := time.Now()
		err := miner.mine(pool)
		miner.resetStats()
		if time.Since(start) > restartResetTime {
			restarts = 0
		}

		for err != nil {
			log.Printf("Device [%d] %s: %v\n", miner.index, miner.device.Name, err)
			if restarts >= maxRestarts {
				log.Printf("Device [%d] %s: still failing after %d restarts, stop\n", miner.index, miner.device.Name, restarts)
				return
			}
			restarts++
			delay := miner.restartDelay * time.Duration(restarts)
			log.Printf("Device [%d] %s: restart %d/%d in %v\n", miner.index, miner.device.Name, restarts, maxRestarts, delay)
			time.Sleep(delay)
			err = miner.restart()
		}
	}
}

// restart releases all OpenCL resources and initializes the device again.
func (miner *Miner) restart() error {
	// The driver may hang here too, let batchTime() show it.
	start := time.Now()
	miner.batchStart.Store(&start)
	defer miner.batchStart.Store(nil)

	miner.free()
	err := miner.init(miner.intensity)
	if err != nil {
		miner.free()
	}
	return err
}

// mine works on the jobs of the pool, it only returns on errors.
func (miner *Miner) mine(pool stratum.PoolIntf) error {
	miner.resetStats()
	lastConnected := time.Now()
	paused := false

	for {
		job := pool.LastJob()
		// wait for first job
		if job == nil {
			time.Sleep(time.Second * 3)
			miner.resetStats()
			continue
		}
		if err := miner.setJob(job.Input(), job.Target, job.ExtraNonce); err != nil {
			return fmt.Errorf("setJob err: %v", err)
		}
		exhausted := false

		for {
			if !sameJob(pool.LastJob(), job) {
				if exhausted {
					miner.resetStats() // do not count the wait
				}
				break
			}
			// Pause if the pool is offline. Do not pause because a job is old:
			// a node sends a new one only for a new block or transaction, so
			// if nobody else mines there is none before this one is solved.
			if pool.Connected() {
				lastConnected = time.Now()
				if paused {
					paused = false
					log.Printf("Pool connected again, miner %d-%s continues", miner.index, miner.device.Name)
					miner.resetStats() // do not count the pause
				}
			} else if time.Since(lastConnected) > miner.offlineLimit {
				if !paused {
					paused = true
					log.Printf("Pool not connected for %v, miner %d-%s pause!", miner.offlineLimit, miner.index, miner.device.Name)
					miner.resetStats() // report 0 while paused
				}
				time.Sleep(time.Second)
				continue
			}
			if exhausted {
				time.Sleep(100 * time.Millisecond)
				continue
			}
			startNonce := job.GetNonce(miner.maxThreads)
			if !nonceInRange(job, startNonce, miner.maxThreads) {
				log.Printf("All nonces of job %s are used, miner %d-%s waits for a new job", job.JobId, miner.index, miner.device.Name)
				exhausted = true
				miner.resetStats()
				continue
			}

			batchStart := time.Now()
			miner.batchStart.Store(&batchStart)
			output, err := miner.runJob(startNonce)
			miner.batchStart.Store(nil)
			if err != nil {
				return fmt.Errorf("RunKernel err: %v", err)
			}
			miner.updateStats()
			if pool.IsFake() {
				continue
			}
			for _, nonce := range output {
				go func(nonce uint32) {
					realNonce := job.ExtraNonce + startNonce + uint64(nonce)

					result, err := pool.SubmitJobWork(job, realNonce)
					if err != nil {
						log.Printf("SubmitJobWork err: %d-%s, 0x%x, %v\n", miner.index, miner.device.Name, realNonce, err)
					} else {
						if result {
							log.Printf("Solutions accepted: %d-%s, 0x%x\n", miner.index, miner.device.Name, realNonce)
						} else {
							log.Printf("Solutions rejected: %d-%s, 0x%x\n", miner.index, miner.device.Name, realNonce)
						}
					}
				}(nonce)
			}
		}
	}
}

func (miner *Miner) setJob(source []byte, target uint64, extraNonce uint64) error {

	runner := miner.runner
	input_buf := miner.input_buf
	output_buf := miner.output_buf
	scratchpads_buf := miner.scratchpads_buf
	states_buf := miner.states_buf

	// input
	input := make([]byte, 128, 128)
	input_len := len(source)
	copy(input[:input_len], source)
	input[input_len] = 0x01
	// numThreads
	numThreads := uint32(miner.maxThreads)

	// set input buffer
	err := cl.WriteBuffer(runner, 0, input_buf, input, true)
	if err != nil {
		return fmt.Errorf("WriteBuffer input_buf err: %v", err)
	}

	// the cn0_cn_gpu params depend on the start nonce, see runJob
	miner.extraNonce = extraNonce
	miner.lostWarned = false

	// kernel params
	k00_args := []cl.KernelParam{
		cl.BufferParam(scratchpads_buf),
		cl.BufferParam(states_buf),
	}

	// kernel params
	k1_args := []cl.KernelParam{
		cl.BufferParam(scratchpads_buf),
		cl.BufferParam(states_buf),
		cl.Param(&numThreads),
	}

	// kernel params
	k2_args := []cl.KernelParam{
		cl.BufferParam(scratchpads_buf),
		cl.BufferParam(states_buf),
		cl.BufferParam(output_buf),
		cl.Param(&target),
		cl.Param(&numThreads),
	}
	err = runner.SetKernelArgs("cn00_cn_gpu", k00_args)
	if err != nil {
		return fmt.Errorf("SetKernelArgs cn00_cn_gpu err: %v", err)
	}
	err = runner.SetKernelArgs("cn1_cn_gpu", k1_args)
	if err != nil {
		return fmt.Errorf("SetKernelArgs cn1_cn_gpu err: %v", err)
	}
	err = runner.SetKernelArgs("cn2", k2_args)
	if err != nil {
		return fmt.Errorf("SetKernelArgs cn2 err: %v", err)
	}
	return nil
}

func (miner *Miner) runJob(startNonce uint64) ([]uint32, error) {

	runner := miner.runner
	output_buf := miner.output_buf

	// output
	var output = make([]uint32, 0x100, 0x100)

	// ===============================================
	// Run kernels loop
	g_intensity := miner.maxThreads
	w_size := uint64(miner.workSize)
	g_thd := g_intensity

	compMode := miner.compMode
	if g_thd%w_size == 0 {
		compMode = 0
	}
	if compMode != 0 {
		// round up to next multiple of w_size
		g_thd = ((g_intensity + w_size - 1) / w_size) * w_size
	}

	// Blocking: the source is Go memory, which must not be used after the call returns.
	err := cl.WriteBuffer(runner, NonceLen*0xFF, output_buf, []uint32{0}, true)
	if err != nil {
		return nil, fmt.Errorf("WriteBuffer output_buf err: %v", err)
	}

	numThreads := uint32(miner.maxThreads)
	baseNonce := miner.extraNonce + startNonce
	k0_args := []cl.KernelParam{
		cl.BufferParam(miner.input_buf),
		cl.BufferParam(miner.scratchpads_buf),
		cl.BufferParam(miner.states_buf),
		cl.Param(&numThreads),
		cl.Param(&baseNonce),
	}
	err = runner.RunKernel("cn0_cn_gpu", 1, nil, []uint64{g_thd}, nil, k0_args, false)
	if err != nil {
		return nil, fmt.Errorf("RunKernel cn0_cn_gpu err: %v", err)
	}

	err = runner.RunKernel("cn00_cn_gpu", 1, nil, []uint64{g_intensity * 64}, []uint64{64}, nil, false)
	if err != nil {
		return nil, fmt.Errorf("RunKernel cn00_cn_gpu err: %v", err)
	}

	err = runner.RunKernel("cn1_cn_gpu", 1, nil, []uint64{g_thd * 16}, []uint64{w_size * 16}, nil, false)
	if err != nil {
		return nil, fmt.Errorf("RunKernel cn1_cn_gpu err: %v", err)
	}

	err = runner.RunKernel("cn2", 2, nil, []uint64{8, g_thd}, []uint64{8, w_size}, nil, false)
	if err != nil {
		return nil, fmt.Errorf("RunKernel cn2 err: %v", err)
	}

	if !busyWait {
		err = miner.waitBatch()
		if err != nil {
			return nil, err
		}
	}

	// ReadBuffer
	err = cl.ReadBuffer(runner, 0, output_buf, output)
	if err != nil {
		return nil, fmt.Errorf("ReadBuffer output_buf err: %v", err)
	}
	resultCount := min(output[0xFF], 0xFF)
	if lost := output[0xFF] - resultCount; lost > 0 && !miner.lostWarned {
		miner.lostWarned = true
		log.Printf("Device [%d] lost %d solutions of a batch: the difficulty is too low, use a lower -intensity", miner.index, lost)
	}
	// return Result
	return output[:resultCount], nil
}

// waitBatch waits until all enqueued kernels are done.
func (miner *Miner) waitBatch() error {
	event, err := miner.runner.EnqueueMarker()
	if err != nil {
		return err
	}
	defer event.Release()
	return miner.waiter.wait(event.Done)
}
