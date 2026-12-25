"""Take single files out of a remote zip with range requests. args: url, out folder, name parts..."""
import sys,io,zipfile,urllib.request,os,ssl
class R(io.RawIOBase):
    def __init__(s,u): s.u=u; r=urllib.request.urlopen(urllib.request.Request(u,method='HEAD')); s.n=int(r.headers['Content-Length']); s.p=0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p=o if w==0 else s.p+o if w==1 else s.n+o; return s.p
    def readinto(s,b):
        if s.p>=s.n: return 0
        e=min(s.p+len(b),s.n)-1; d=urllib.request.urlopen(urllib.request.Request(s.u,headers={'Range':f'bytes={s.p}-{e}'})).read(); b[:len(d)]=d; s.p+=len(d); return len(d)
z=zipfile.ZipFile(io.BufferedReader(R(sys.argv[1]),1<<20))
for i in z.infolist():
    print(i.filename,i.file_size)
    if any(k in i.filename for k in sys.argv[3:]): z.extract(i,sys.argv[2])
