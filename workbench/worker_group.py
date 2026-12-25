"""Keep all subprocesses of one local analysis in a private lifetime group."""
import os
import signal
import subprocess

if os.name=='nt':
    import ctypes as C
    from ctypes import wintypes as W
    class _Limits(C.Structure):
        _fields_=[('process_time',C.c_longlong),('job_time',C.c_longlong),('flags',W.DWORD),
                  ('minimum',C.c_size_t),('maximum',C.c_size_t),('limit',W.DWORD),
                  ('affinity',C.c_size_t),('priority',W.DWORD),('scheduler',W.DWORD)]
    class _Extended(C.Structure):
        _fields_=[('basic',_Limits),('io',C.c_ulonglong*6),('process_limit',C.c_size_t),
                  ('job_limit',C.c_size_t),('peak_process',C.c_size_t),('peak_job',C.c_size_t)]
    kernel=C.WinDLL('kernel32',use_last_error=True)
    def _kernel(name,out,*params):
        fn=getattr(kernel,name)
        fn.argtypes=params
        fn.restype=out
        return fn
    _new=_kernel('CreateJobObjectW',W.HANDLE,C.c_void_p,W.LPCWSTR)
    _set=_kernel('SetInformationJobObject',W.BOOL,W.HANDLE,C.c_int,C.c_void_p,W.DWORD)
    _assign=_kernel('AssignProcessToJobObject',W.BOOL,W.HANDLE,W.HANDLE)
    _end=_kernel('TerminateJobObject',W.BOOL,W.HANDLE,W.UINT)
    _close=_kernel('CloseHandle',W.BOOL,W.HANDLE)

class Group:
    """Called only with the Popen object created for the current GUI job."""
    def __init__(self,proc):
        self.proc=proc
        self.handle=None
        if os.name=='nt':
            job=_new(None,None)
            if not job:return
            limits=_Extended()
            limits.basic.flags=0x2000 # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if _set(job,9,C.byref(limits),C.sizeof(limits)) and _assign(job,int(proc._handle)):
                self.handle=job
            else:_close(job)
    def close(self):
        if self.handle:
            _close(self.handle)
            self.handle=None
    def cancel(self):
        p=self.proc
        if p.poll() is not None:return
        if self.handle and _end(self.handle,1):return
        if os.name!='nt':
            try:os.killpg(p.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            return
        # Some managed Windows systems prohibit nested jobs. Only stop this child tree.
        try:
            tool=os.path.join(os.environ['SystemRoot'],'System32','taskkill.exe')
            subprocess.run([tool,'/T','/F','/PID',str(p.pid)],stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                           timeout=4,creationflags=subprocess.CREATE_NO_WINDOW,check=True)
        except (OSError,KeyError,subprocess.SubprocessError):
            if p.poll() is None:p.terminate()
