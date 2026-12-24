"""Floor plan as a user would click it: corridor boxes read off the CAD walls (metres), and which boxes each section walked through.
args: floor, project folder. Adds floorplan/plan.json and rooms: to project.yaml. No doors: these corridors run into each other without one."""
import sys,yaml; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from floorsplat.space.model import SpaceModel
B={'BE_2':({'c1':(67.2,18,70.6,56.7),'c2':(70.6,47.7,95.4,50),'c3':(47.4,34.2,67.2,36),'c4':(70.6,34.2,88.2,36),'c5':(85.3,27,87.2,34.2),'c6':(45,18,47.4,48.9),
'c7':(14.4,48.9,67.2,51.3),'c8':(12,18.4,14.4,52.5)},dict(a=['c1','c2'],b=['c1'],c=['c4','c5'],d=['c3','c6'],e=['c6','c7'],f=['c7','c8'])),
'E2_2':({'n1':(2.5,39.7,54.8,41.5),'mid':(54.8,28,58.4,42.7),'n2':(58.4,39.7,122.5,41.4),'hall':(53,21,63,28),'s1':(63,21,117,24),'el':(114.8,24,117,39.7),
's2':(9,27.8,53,30),'wl':(10.7,30,13,39.7)},dict(a=['n1'],b=['mid','hall'],c=['hall','s1'],d=['el','n2'],e=['n2'],f=['mid'],g=['s2'],h=['wl','n1']))}
F,p=sys.argv[1],Path(sys.argv[2]); m=SpaceModel({'kind':'boxes'})
for k,(a,b,c,d) in B[F][0].items(): m.add_box_room(((a+c)/2,(b+d)/2),(c-a,d-b),id=k,name=k)
(p/'floorplan').mkdir(exist_ok=True); m.save(p/'floorplan/plan.json')
y=yaml.safe_load(open(p/'project.yaml'))
for s in y['sections']: s['rooms']=B[F][1][s['name']]
yaml.safe_dump(y,open(p/'project.yaml','w'),sort_keys=False)
