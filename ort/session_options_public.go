package ort

import (
	"fmt"
	"runtime"
	"unsafe"
)

// NewSessionOptions creates a fresh SessionOptions handle. Callers must
// Destroy() the returned options when they are no longer needed
// (NewAdvancedSession does NOT take ownership). InitializeEnvironment must
// have been called first.
func NewSessionOptions() (*SessionOptions, error) {
	ortCallMu.RLock()
	defer ortCallMu.RUnlock()

	mu.Lock()
	if ortAPI == nil || createSessionOptionsFunc == nil {
		mu.Unlock()
		return nil, fmt.Errorf("ONNX Runtime not initialized")
	}
	createOptions := createSessionOptionsFunc
	mu.Unlock()

	var handle uintptr
	status := createOptions(&handle)
	if status != 0 {
		msg := getErrorMessage(status)
		releaseStatus(status)
		return nil, fmt.Errorf("create session options: %s", msg)
	}

	opts := &SessionOptions{handle: handle}
	runtime.SetFinalizer(opts, func(o *SessionOptions) {
		_ = o.Destroy()
	})
	return opts, nil
}

// Destroy releases the underlying OrtSessionOptions. Safe to call multiple
// times.
func (o *SessionOptions) Destroy() error {
	if o == nil || o.handle == 0 {
		return nil
	}
	ortCallMu.RLock()
	defer ortCallMu.RUnlock()

	mu.Lock()
	release := releaseSessionOptionsFunc
	mu.Unlock()
	if release == nil {
		return fmt.Errorf("ONNX Runtime not initialized")
	}
	release(o.handle)
	o.handle = 0
	runtime.SetFinalizer(o, nil)
	return nil
}

// SetIntraOpNumThreads sets the number of threads used to parallelize the
// execution within an op. n=0 lets ORT pick a default based on detected
// cores. Returns an error if the underlying ORT call fails.
func (o *SessionOptions) SetIntraOpNumThreads(n int) error {
	if o == nil || o.handle == 0 {
		return fmt.Errorf("session options not initialized")
	}
	ortCallMu.RLock()
	defer ortCallMu.RUnlock()

	mu.Lock()
	set := setIntraOpNumThreadsFunc
	mu.Unlock()
	if set == nil {
		return fmt.Errorf("ONNX Runtime not initialized")
	}

	// #nosec G115 -- n is an int provided by the caller; values outside int32
	// range are bugs the caller must avoid.
	status := set(o.handle, int32(n))
	if status != 0 {
		msg := getErrorMessage(status)
		releaseStatus(status)
		return fmt.Errorf("set intra-op num threads: %s", msg)
	}
	o.intraOpNumThreads = n
	return nil
}

// SetInterOpNumThreads sets the number of threads used to parallelize the
// execution across ops (only relevant when ExecutionMode is Parallel).
func (o *SessionOptions) SetInterOpNumThreads(n int) error {
	if o == nil || o.handle == 0 {
		return fmt.Errorf("session options not initialized")
	}
	ortCallMu.RLock()
	defer ortCallMu.RUnlock()

	mu.Lock()
	set := setInterOpNumThreadsFunc
	mu.Unlock()
	if set == nil {
		return fmt.Errorf("ONNX Runtime not initialized")
	}

	// #nosec G115 -- see SetIntraOpNumThreads.
	status := set(o.handle, int32(n))
	if status != 0 {
		msg := getErrorMessage(status)
		releaseStatus(status)
		return fmt.Errorf("set inter-op num threads: %s", msg)
	}
	o.interOpNumThreads = n
	return nil
}

// EnableProfiling turns on ORT's built-in profiler. ORT writes a JSON file
// named <prefix>_<timestamp>.json next to the working directory when the
// session is destroyed. The JSON contains per-op timings, useful for
// finding the inference hotspot.
func (o *SessionOptions) EnableProfiling(filePrefix string) error {
	if o == nil || o.handle == 0 {
		return fmt.Errorf("session options not initialized")
	}
	ortCallMu.RLock()
	defer ortCallMu.RUnlock()

	mu.Lock()
	enable := enableProfilingFunc
	mu.Unlock()
	if enable == nil {
		return fmt.Errorf("ONNX Runtime not initialized")
	}

	prefixPtr, backing, err := goStringToORTChar(filePrefix)
	if err != nil {
		return fmt.Errorf("convert prefix: %w", err)
	}

	status := enable(o.handle, prefixPtr)
	runtime.KeepAlive(backing)
	if status != 0 {
		msg := getErrorMessage(status)
		releaseStatus(status)
		return fmt.Errorf("enable profiling: %s", msg)
	}
	o.enableProfiling = true
	return nil
}

// AppendExecutionProvider attaches a generic Execution Provider by name
// (e.g. "XNNPACK", "CoreML") with a string-keyed string-valued option
// map. The underlying C API is OrtSessionOptionsAppendExecutionProvider.
func (o *SessionOptions) AppendExecutionProvider(name string, providerOptions map[string]string) error {
	if o == nil || o.handle == 0 {
		return fmt.Errorf("session options not initialized")
	}
	if name == "" {
		return fmt.Errorf("execution provider name is required")
	}
	ortCallMu.RLock()
	defer ortCallMu.RUnlock()

	mu.Lock()
	appendEP := appendExecutionProviderFunc
	mu.Unlock()
	if appendEP == nil {
		return fmt.Errorf("ONNX Runtime not initialized")
	}

	namePtr, nameBacking, err := goStringToORTChar(name)
	if err != nil {
		return fmt.Errorf("convert provider name: %w", err)
	}

	var keysPtr, valuesPtr *uintptr
	var keysBacking, valuesBacking []any
	if len(providerOptions) > 0 {
		keys := make([]uintptr, 0, len(providerOptions))
		values := make([]uintptr, 0, len(providerOptions))
		keysBacking = make([]any, 0, len(providerOptions))
		valuesBacking = make([]any, 0, len(providerOptions))
		for k, v := range providerOptions {
			kp, kb, kerr := goStringToORTChar(k)
			if kerr != nil {
				return fmt.Errorf("convert key %q: %w", k, kerr)
			}
			vp, vb, verr := goStringToORTChar(v)
			if verr != nil {
				return fmt.Errorf("convert value for key %q: %w", k, verr)
			}
			keys = append(keys, kp)
			values = append(values, vp)
			keysBacking = append(keysBacking, kb)
			valuesBacking = append(valuesBacking, vb)
		}
		// #nosec G103 -- slice header pointer for purego FFI.
		keysPtr = (*uintptr)(unsafe.Pointer(&keys[0]))
		valuesPtr = (*uintptr)(unsafe.Pointer(&values[0]))
		defer runtime.KeepAlive(keys)
		defer runtime.KeepAlive(values)
	}

	status := appendEP(o.handle, namePtr, keysPtr, valuesPtr, uintptr(len(providerOptions)))
	runtime.KeepAlive(nameBacking)
	runtime.KeepAlive(keysBacking)
	runtime.KeepAlive(valuesBacking)
	if status != 0 {
		msg := getErrorMessage(status)
		releaseStatus(status)
		return fmt.Errorf("append execution provider %q: %s", name, msg)
	}
	return nil
}
