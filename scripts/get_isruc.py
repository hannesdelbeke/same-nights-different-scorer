#!/usr/bin/env python3
"""Fetch only the score text files (scorer 1 and 2) of ISRUC-Sleep cohort I from the authors' public MEGA folder."""
import json,base64,struct,sys,time,urllib.request,re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from cryptography.hazmat.primitives.ciphers import Cipher,algorithms as A,modes as M
b=lambda s:base64.urlsafe_b64decode(s+'='*(-len(s)%4))
H,K="QJgDQDDZ",b("ZMDj3w82msavACurqP48IA")     # the folder linked from https://sleeptight.isr.uc.pt
def api(q):
    for w in (2,5,12,None):
        try:
            r=json.load(urllib.request.urlopen(urllib.request.Request(f"https://g.api.mega.co.nz/cs?id={int(time.time())}&n={H}",json.dumps([q]).encode(),{"Content-Type":"application/json","User-Agent":"python"}),timeout=30))
            if isinstance(r,list) and not isinstance(r[0],int): return r[0]
        except Exception as e: r=e
        if w is None: raise RuntimeError(r)
        time.sleep(w)
def dec(k,mode,d): c=Cipher(A.AES(k),mode).decryptor(); return c.update(d)+c.finalize()


def main(O):
    O.mkdir(parents=True,exist_ok=True)
    N=api({"a":"f","c":1,"r":1,"ca":1})['f']; T={}
    for n in N:
        if ':' not in n.get('k',''): continue
        k=dec(K,M.ECB(),b(n['k'].split(':')[-1].split('/')[0])); ak=k if len(k)==16 else bytes(x^y for x,y in zip(k[:16],k[16:]))
        a=dec(ak,M.CBC(bytes(16)),b(n['a'])).rstrip(b'\0').decode('utf8','replace'); m=re.search(r'"n":"([^"]+)"',a); T[n['h']]=(m[1] if m else '?',n['t'],k,ak,n.get('s'),n['p'])
    F=[(h,v) for h,v in T.items() if v[1]==0]; print('files',len(F),'txt',sum(v[0].endswith('.txt') for _,v in F),'examples',[v[0] for _,v in F][:6])
    def dl(x):
        h,(n,t,k,ak,s,p)=x; f=O/n
        if f.exists(): return 1
        try:
            g=api({"a":"g","g":1,"n":h}); d=urllib.request.urlopen(urllib.request.Request(g['g'],headers={"User-Agent":"python"}),timeout=40).read(); c=Cipher(A.AES(ak),M.CTR(k[16:24]+bytes(8))).decryptor(); f.write_bytes(c.update(d)+c.finalize()); return 1
        except Exception as e: print(n,e); return 0
    W=[x for x in F if re.fullmatch(r'\d+_[12]\.txt',x[1][0])]
    with ThreadPoolExecutor(3) as ex: print(len(W),'wanted, got',sum(ex.map(dl,W)))
