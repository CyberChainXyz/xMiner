package main

import (
	"syscall"
	"time"
	"unsafe"
)

var (
	kernel32                  = syscall.NewLazyDLL("kernel32.dll")
	queryPerformanceCounter   = kernel32.NewProc("QueryPerformanceCounter")
	queryPerformanceFrequency = kernel32.NewProc("QueryPerformanceFrequency")

	clockFrequency = func() int64 {
		var frequency int64
		queryPerformanceFrequency.Call(uintptr(unsafe.Pointer(&frequency)))
		return frequency
	}()
)

// clock returns the time since an arbitrary start. On Windows time.Now only
// advances with the system timer, by default every 15.6ms. That is too coarse
// to wait for batches of 10ms.
func clock() time.Duration {
	// Both functions never fail since Windows XP.
	var counter int64
	queryPerformanceCounter.Call(uintptr(unsafe.Pointer(&counter)))
	// Split, because counter * time.Second overflows after some minutes.
	seconds, rest := counter/clockFrequency, counter%clockFrequency
	return time.Duration(seconds)*time.Second + time.Duration(rest)*time.Second/time.Duration(clockFrequency)
}
