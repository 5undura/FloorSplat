from harness import *
# name: (group, sections {name: spec}, ref, {name: perturbation or 'x,y shift in m'}, kind)
T={}
def add(name,tag,secs,ref,pert,kind,split,damage=None): T[name]=dict(tag=tag,secs=secs,ref=ref,pert=pert,kind=kind,split=split,damage=damage or {})
BE={n:'BE_2/'+n for n in 'abcdef'}; E2={n:'E2_2/'+n for n in 'abdfh'}
G=dict(dx=.3,dy=.2,yaw=3,s=1.05); A=['a']
sub=lambda D,k:{n:D[n] for n in k}
R0=dict(dx=.55,dy=.4,s=1.05)
P={'BE':BE,'E2':E2}
# real sections, kind = what is wrong before link: good (both sections and start fine), fold (a section is), wrong (start is)
add('BE_ab',"BE",sub(BE,'ab'),'a',dict(b=R0),'fold','choose')
add('BE_abc_a',"BE",sub(BE,'abc'),'a',dict(b=R0,c=dict(dx=4,dy=14,yaw=1,s=.98)),'fold+wrong','choose')
add('BE_abc_b',"BE",sub(BE,'abc'),'a',dict(b=R0,c=dict(dx=-18.8,yaw=1,s=.98)),'fold+wrong','choose')
add('BE_ac',"BE",sub(BE,'ac'),'a',dict(c=dict(dx=4,dy=14,yaw=1,s=.98)),'wrong','choose')
add('BE_ae',"BE",sub(BE,'ae'),'a',dict(e=dict(dx=26,yaw=2)),'wrong','choose')
add('BE_ce',"BE",sub(BE,'ce'),'c',dict(e=dict(dx=26,dy=-15,yaw=180)),'wrong','choose')
add('BE_ad',"BE",sub(BE,'ad'),'a',dict(d=dict(dx=22,dy=14,yaw=1)),'fold+wrong','choose')
add('BE_bf',"BE",sub(BE,'bf'),'b',dict(f=dict(dx=55,dy=1,yaw=2)),'fold+wrong','choose')
add('BE_af',"BE",sub(BE,'af'),'a',dict(f=dict(dx=70,dy=14,yaw=90)),'wrong','choose')
BS=dict(d=dict(dy=-60),e=dict(dy=60),f=dict(dx=-60))
add('Xall_b',"BE",BE,'a',dict(b=R0,c=dict(dx=-18.8,yaw=1,s=.98),**BS),'fold+wrong','choose')
add('Xall_a',"BE",BE,'a',dict(b=R0,c=dict(dx=4,dy=14,yaw=1,s=.98),**BS),'fold+wrong','choose')
for n,(s,a,b) in dict(a=('BE_2/a','0-270','180-432'),c=('BE_2/c','0-115','75-183'),e=('BE_2/e','0-105','65-169'),f=('BE_2/f','0-205','130-329')).items():
    t='BEp'+n; D=dict(A=f'{s}:{a}',B=f'{s}:{b}'); P[t]=D
    add(t+'_good',t,D,'A',dict(B=G),'good','choose')
    add(t+'_drift',t,D,'A',dict(B=G),'good','choose',dict(B=dict(bend=3,grow=.03)))
    add(t+'_bend',t,D,'A',dict(B=G),'fold','choose',dict(B=dict(bend=25)))
    add(t+'_fold',t,D,'A',dict(B=G),'fold','choose',dict(B=dict(fold=(.6,180))))
    add(t+'_slip',t,D,'A',dict(B=dict(dx=6,yaw=2)),'wrong','choose')
H_='heldout'
add('E2_bf_good','E2',sub(E2,'bf'),'b',dict(f=G),'good',H_)
add('E2_bf_8m','E2',sub(E2,'bf'),'b',dict(f=dict(dy=8,yaw=1)),'wrong',H_)
add('E2_bf_180','E2',sub(E2,'bf'),'b',dict(f=dict(yaw=180)),'wrong',H_)
add('E2_ad','E2',sub(E2,'ad'),'a',dict(d=dict(dx=-85,dy=6,yaw=90)),'wrong',H_)
add('E2_bd','E2',sub(E2,'bd'),'b',dict(d=dict(dx=-59,dy=-2)),'wrong',H_)
add('E2_bh','E2',sub(E2,'bh'),'b',dict(h=dict(dx=45,dy=-2,yaw=1)),'wrong',H_)
add('E2_dh','E2',sub(E2,'dh'),'d',dict(h=dict(dx=103,yaw=180)),'wrong',H_)
add('E2_bfd','E2',sub(E2,'bfd'),'b',dict(f=G,d=dict(dx=-59,dy=-2)),'wrong',H_)
for n,(s,a,b) in dict(a=('E2_2/a','60-330','240-497'),b=('E2_2/b','0-130','85-210'),d=('E2_2/d','0-85','50-132'),f=('E2_2/f','0-75','45-120'),h=('E2_2/h','0-65','40-104')).items():
    t='E2p'+n; D=dict(A=f'{s}:{a}',B=f'{s}:{b}'); P[t]=D
    add(t+'_good',t,D,'A',dict(B=G),'good',H_)
    add(t+'_drift',t,D,'A',dict(B=G),'good',H_,dict(B=dict(bend=3,grow=.03)))
    add(t+'_bend',t,D,'A',dict(B=G),'fold',H_,dict(B=dict(bend=25)))
    add(t+'_fold',t,D,'A',dict(B=G),'fold',H_,dict(B=dict(fold=(.6,180))))
    add(t+'_slip',t,D,'A',dict(B=dict(dy=5,yaw=2)),'wrong',H_)
Q=dict(dx=.4,dy=.2,yaw=6,s=1.08)
for n,(a,b) in {'F1':('0_4400:550-950','5000_6120'),'F2':('1200_5600:0-300','0_1120'),'F3':('3200_7600:0-300','1000_2120'),'F4':('3800_8200:0-300','2600_3720'),'F5':('1200_5600:650-1050','6800_7920'),'F6':('0_4400:0-300','6800_7920'),'F7':('1800_6200:255-555','0_1120')}.items():
    D=dict(A='flat/'+a,B='flat/'+b); P[n]=D
    add(n+'_good',n,D,'A',dict(B=Q),'good',H_)
    add(n+'_off',n,D,'A',dict(B=dict(dx=1.5,dy=1,yaw=90)),'wrong',H_)
D=dict(A='flat/1200_5600:650-1050',B='flat/6800_7920_global'); P['F5g']=D; add('F5_bent','F5g',D,'A',dict(B=Q),'fold',H_)
def run(name):
    t=T[name]; X={n:section(s) for n,s in t['secs'].items()}
    for n,d in t['damage'].items(): X[n]=warp(X[n],**d)
    st={n:perturb(x,**t['pert'].get(n,{})) for n,x in X.items()}
    g={n:section(s) for n,s in P[t['tag']].items()}
    if t['tag']=='E2': base_e2(g)
    if t['tag'][2:3]=='p':
        F=t['tag'][:2]; par=base_e2({n:section(s) for n,s in E2.items()}) if F=='E2' else H/'base/BE'; base_parts(t['tag'],par,t['tag'][3:],g)
    try: trial(name,t['tag'],X,st,t['ref'],group=g)
    except Exception as e: print('FAILED',name,repr(e)[:300],flush=True); (H/OUT).mkdir(exist_ok=True); (H/OUT/(name+'.fail')).write_text(repr(e))
if __name__=='__main__':
    L=[n for n in T if any(n.startswith(a) for a in sys.argv[1:])] if sys.argv[1:] else list(T)
    print(len(L),'trials'); [run(n) for n in L]
