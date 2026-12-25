"""R/cli checks PROCESSOR_ARCHITECTURE. Some Windows launchers omit that variable."""
import os,ctypes
def environment():
    env=dict(os.environ)
    if os.name=='nt' and not env.get('PROCESSOR_ARCHITECTURE'):
        info=ctypes.create_string_buffer(64)
        ctypes.windll.kernel32.GetNativeSystemInfo(ctypes.byref(info))
        machine={9:'AMD64',12:'ARM64',0:'x86'}.get(int.from_bytes(info.raw[:2],'little'))
        if not machine:raise ValueError('Unknown Windows architecture.')
        env['PROCESSOR_ARCHITECTURE']=machine
    for k in ('LANG','LC_ALL','LC_CTYPE'):
        if os.name=='nt' and env.get(k,'').upper()=='C.UTF-8':env.pop(k,None)
    return env
