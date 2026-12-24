//go:build !windows

package main

import "time"

var clockStart = time.Now()

// clock returns the time since an arbitrary start.
func clock() time.Duration {
	return time.Since(clockStart)
}
