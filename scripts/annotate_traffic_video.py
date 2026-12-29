"""Annotate traffic video with vehicles, detected plates and Latin OCR."""
import argparse, json, os, sys, time
from pathlib import Path
os.environ.setdefault('KERAS_BACKEND','torch')
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE','1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2
from PIL import Image
from ultralytics import YOLO
from trafficvision.plate_ocr import PlateOCR
from trafficvision.plate_selection import select_plate, PlateConfirmation
from trafficvision.overlay import box, draw_frame, CarPlates, DisplayNumbers

DEFAULT_VEHICLE_MODEL=ROOT/'data/staged/vehicle-runs-rfdetr-v1/best_vehicle_rfdetr_medium.pth'
DEFAULT_PLATE_MODEL=ROOT/'data/staged/models/plate-yolo26n-finetuned-best.pt'
DEFAULT_OCR_MODEL=ROOT/'experiments/m2/ocr-blend-v4e3-a70/model.keras'
TRACK_LOW=0.3   # vehicle boxes down to this score are passed to the tracker to keep existing tracks alive
class _Dets:
 """Minimal detections object in the form Ultralytics' ByteTrack expects."""
 def __init__(self,xyxy,conf,cls):self.xyxy=xyxy;self.conf=conf;self.cls=cls
 @property
 def xywh(self):
  import numpy as np;x=self.xyxy
  return np.stack([(x[:,0]+x[:,2])/2,(x[:,1]+x[:,3])/2,x[:,2]-x[:,0],x[:,3]-x[:,1]],1) if len(x) else np.zeros((0,4))
 def __len__(self):return len(self.conf)
 def __getitem__(self,i):return _Dets(self.xyxy[i],self.conf[i],self.cls[i])
class VehicleTracker:
 """Give every vehicle a stable ID across frames (ByteTrack: box overlap plus motion prediction)."""
 def __init__(self,conf,fps,stride,id_offset=0):
  self.id_offset=id_offset
  from types import SimpleNamespace
  from ultralytics.trackers.byte_tracker import BYTETracker
  self.t=BYTETracker(SimpleNamespace(track_high_thresh=conf,track_low_thresh=TRACK_LOW,new_track_thresh=conf,track_buffer=max(1,int(2*fps/stride)),match_thresh=0.8,fuse_score=True))
 def __call__(self,veh):
  import numpy as np
  if not veh:self.t.update(_Dets(np.zeros((0,4)),np.zeros(0),np.zeros(0)));return []
  d=_Dets(np.array([v['xy'] for v in veh],float),np.array([v.get('conf',1.0) for v in veh],float),np.array([v.get('cls',0) for v in veh],float))
  out=[]
  for row in self.t.update(d):
   v=dict(veh[int(row[7])]);v['id']=int(row[4])+self.id_offset;out.append(v)
  return out
class RFDETRVehicles:
 """RF-DETR Medium vehicle detector (classes: bicycle, car, motorcycle, bus, truck)."""
 def __init__(self,path,conf):
  from rfdetr import RFDETR
  self.model=RFDETR.from_checkpoint(str(path));self.conf=conf
  cn=getattr(self.model,'class_names',None);self.names=dict(cn) if isinstance(cn,dict) else dict(enumerate(cn))
 def __call__(self,frame_bgr):
  det=self.model.predict(Image.fromarray(cv2.cvtColor(frame_bgr,cv2.COLOR_BGR2RGB)),threshold=min(self.conf,TRACK_LOW))
  conf=det.confidence.tolist() if det.confidence is not None else [1.0]*len(det.xyxy)
  return [{'xy':[float(v) for v in xy],'label':str(self.names[int(c)]),'cls':int(c),'conf':float(s)} for xy,c,s in zip(det.xyxy.tolist(),det.class_id.tolist(),conf)]

def plates_on_vehicles(frame,image,cars,plate,a,W,H):
 """Look for one plate inside each vehicle, cropped from the full-resolution frame."""
 crops,meta=[],[]
 for v in cars:
  if v['label']=='bicycle':continue
  x1,y1,x2,y2=v['xy'];bw,bh=x2-x1,y2-y1;m=.05
  ox,oy,ex,ey=max(0,int(x1-bw*m)),max(0,int(y1-bh*m)),min(W,int(x2+bw*m)),min(H,int(y2+bh*m))
  if ex-ox<8 or ey-oy<8:continue
  crops.append(frame[oy:ey,ox:ex]);meta.append((v,ox,oy))
 out=[]
 if not crops:return out
 for r,(v,ox,oy) in zip(plate.detector.predict(source=crops,device=a.device,imgsz=a.plate_imgsz,conf=a.plate_conf,verbose=False),meta):
  candidates=[]
  for b in r.boxes:
   x,y,u,t=b.xyxy[0].tolist()
   candidates.append(([x+ox,y+oy,u+ox,t+oy],float(b.conf[0])))
  best,decisions=select_plate(v['xy'],candidates,a)
  if best and getattr(a,'confirmation',None) and not a.confirmation.accept(a.frame,v['id'],v['xy'],*best):
   for decision in decisions:
    if decision['reason'] in ('ocr_eligible','detection_only'):decision['reason']='unconfirmed'
   best=None
  if a.audit:
   a.audit.write(json.dumps(dict(frame=a.frame,track=v['id'],vehicle=v['xy'],candidates=decisions))+'\n')
  if best is None:continue
  xy,c=best
  reading=plate.read_box(image,xy) if image is not None and xy[2]-xy[0]>=a.ocr_min_width else None
  text,alt=reading or ('',None)
  quality=1.0
  if text and a.sharpness_vote:
   l,t,r,b=map(int,xy)
   patch=frame[max(0,t):b,max(0,l):r]
   if patch.size:
    sharp=cv2.Laplacian(cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY),cv2.CV_64F).var()
    quality=0.5+sharp/(sharp+100)
  out.append(dict(box=xy,confidence=c,text=text,text_alt=alt,car=v['id'],matched=True,quality=quality))
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');p.add_argument('--seconds',type=float,default=180);p.add_argument('--stride',type=int,default=1);p.add_argument('--device',default='cpu');p.add_argument('--vehicle-model',default=str(DEFAULT_VEHICLE_MODEL),help='RF-DETR .pth checkpoint, or an Ultralytics .pt');p.add_argument('--vehicle-conf',type=float,default=.6);p.add_argument('--plate-conf',type=float,default=.2,help='plate detector confidence threshold');p.add_argument('--plate-model',default=str(DEFAULT_PLATE_MODEL),help='Ultralytics plate detector (default: fine-tuned YOLO26n)');p.add_argument('--ocr-model',default=str(DEFAULT_OCR_MODEL),help='full .keras OCR model (default: v4 blend, 70% fine-tuned + 30% original)');p.add_argument('--compare-ocr-model',default=None,help='second full .keras OCR model run on the same crops');p.add_argument('--plate-voting',action=argparse.BooleanOptionalAction,default=True,help='show the most common reading per plate track instead of the raw reading of each frame');p.add_argument('--plate-imgsz',type=int,default=640,help='plate detector input size in pixels (frames are never resized by the script)');p.add_argument('--vote-window',type=int,default=60,help='readings kept per plate track when voting is on (whole-frame mode only; with --plate-on-vehicles every reading of a vehicle counts)');p.add_argument('--plate-on-vehicles',action=argparse.BooleanOptionalAction,default=True,help='look for plates inside each tracked vehicle (cropped at full resolution) instead of the whole frame');p.add_argument('--min-plate-reads',type=int,default=3,help='show a vehicle\'s plate text only after this many non-empty plate readings');p.add_argument('--plate-min-width',type=int,default=8,help='ignore plates narrower than this many pixels in the full-resolution frame');p.add_argument('--plate-min-aspect',type=float,default=1.0,help='smallest plate width/height kept');p.add_argument('--plate-max-aspect',type=float,default=6.0,help='largest plate width/height kept');p.add_argument('--plate-min-height-frac',type=float,default=0.35,help='plate centre must be below this fraction of the vehicle box height');p.add_argument('--frame-offset',type=int,default=0,help='added to frame numbers in the log (when a long video is processed in pieces)');p.add_argument('--id-offset',type=int,default=0,help='added to vehicle IDs (keeps IDs unique across pieces of one video)');p.add_argument('--min-track-frames',type=int,default=5,help='a vehicle gets a number once it has been seen in this many frames');p.add_argument('--tracks-out',default=None,help='write per-frame vehicle boxes, track IDs and plate readings as JSON lines (for scripts/render_tracks.py)');p.add_argument('--no-video',action='store_true',help='do not write the annotated video (use with --tracks-out)');p.add_argument('--config',default=None,help='JSON file with default settings (command-line options override it); see configs/video-demo.json');p.add_argument('--log-csv',default=None,help='write every plate reading (frame, box, text, text_alt)');p.add_argument('--confirm-plates',action='store_true',help='require two consistent strong plate detections in vehicle mode');p.add_argument('--sharpness-vote',action='store_true',help='weight OCR votes by focus as well as width');p.add_argument('--plate-audit',help='JSONL of vehicle crops and candidate decisions before OCR');p.add_argument('--ocr-min-width',type=int,default=25);cf=p.parse_known_args()[0].config
 if cf:
  cfg=json.load(open(cf));known={x.dest for x in p._actions};bad=[k for k in cfg if not k.startswith('_') and k not in known]
 
  if bad:p.error('unknown setting in config: '+', '.join(bad))
  p.set_defaults(**{k:v for k,v in cfg.items() if not k.startswith('_')})
 a=p.parse_args();a.vote_window=a.vote_window if a.plate_voting else 0
 if a.seconds<=0 or a.stride<1:p.error('seconds must be > 0 and stride must be >= 1')
 cap=cv2.VideoCapture(a.input)
 if not cap.isOpened():raise RuntimeError('Cannot open input video')
 fps=cap.get(cv2.CAP_PROP_FPS);w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
 if not fps or fps<=0 or not w or not h:raise ValueError('Invalid video dimensions or FPS')
 limit=min(total, int(fps*a.seconds)) if total else int(fps*a.seconds)
 Path(a.output).parent.mkdir(parents=True,exist_ok=True)
 writer=None if a.no_video else cv2.VideoWriter(a.output,cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
 if writer is not None and not writer.isOpened():raise RuntimeError('Cannot open video writer')
 if a.confirm_plates and not a.plate_on_vehicles:p.error('--confirm-plates requires vehicle crops')
 a.confirmation=PlateConfirmation(fps) if a.confirm_plates else None
 a.audit=open(a.plate_audit,'x') if a.plate_audit else None
 tracks_f=open(a.tracks_out,'w') if a.tracks_out else None;numbers=DisplayNumbers(a.min_track_frames)
 for k,f in (('--plate-model',a.plate_model),('--ocr-model',a.ocr_model)):
  if not Path(f).exists():p.error(f'{k} file not found: {f} (download the model from the Hugging Face cards in the README)')
 vehicles=RFDETRVehicles(a.vehicle_model,a.vehicle_conf) if a.vehicle_model.endswith('.pth') else YOLO(a.vehicle_model,task='detect');plate=PlateOCR(confidence=a.plate_conf,device=a.device,ocr_model=a.ocr_model,compare_ocr_model=a.compare_ocr_model,imgsz=a.plate_imgsz);logrows=[];voter=PlateVoter(a.vote_window,a.stride,w/960);tracker=VehicleTracker(a.vehicle_conf,fps,a.stride,a.id_offset);cars=CarPlates(a.min_plate_reads)
 if a.plate_model:plate.detector=YOLO(a.plate_model,task='detect');print('PLATE DETECTOR:',a.plate_model,flush=True)
 print('Vehicle model:',a.vehicle_model,'| class names:',vehicles.names,'input frames:',limit,'fps:',fps,flush=True)
 veh=[];plates=[];n=0;counts={'vehicle_instances':0,'plates':0,'matched':0};start=time.monotonic()
 try:
  while n<limit:
   ok,frame=cap.read()
   if not ok:break
   if n%a.stride==0:
    if isinstance(vehicles,RFDETRVehicles):veh=vehicles(frame)
    else:
     detections=vehicles.predict(frame,device=a.device,imgsz=640,conf=min(a.vehicle_conf,TRACK_LOW),verbose=False)[0]
     veh=[{'xy':b.xyxy[0].tolist(),'label':str(vehicles.names[int(b.cls[0])]),'cls':int(b.cls[0]),'conf':float(b.conf[0])} for b in detections.boxes]
    veh=tracker(veh);numbers.update(v['id'] for v in veh)
    image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    a.frame=n+a.frame_offset
    if a.plate_on_vehicles:plates=plates_on_vehicles(frame,image,veh,plate,a,w,h)
    else:
     plates=plate(image);voter.update(n,plates)
     for pp in plates:                                    # give each plate to the smallest vehicle that contains its centre
      x1,y1,x2,y2=pp['box'];cx=(x1+x2)/2;cy=(y1+y2)/2
      inside=[v for v in veh if v['xy'][0]<=cx<=v['xy'][2] and v['xy'][1]<=cy<=v['xy'][3]]
      pp['matched']=bool(inside);pp['car']=min(inside,key=lambda v:(v['xy'][2]-v['xy'][0])*(v['xy'][3]-v['xy'][1]))['id'] if inside else -1
    for pp in plates:
     if pp['car']>=0:cars.add(pp['car'],pp['text'],(pp['box'][2]-pp['box'][0])*pp.get('quality',1))
     pp['voted']=(cars.text(pp['car']) if pp['car']>=0 else pp.get('voted','')) if a.vote_window>0 else pp['text']
     x1,y1,x2,y2=pp['box'];logrows.append((n+a.frame_offset,numbers.get(pp['car']) or '',pp['car'],round(x1),round(y1),round(x2),round(y2),round(pp['confidence'],3),pp['text'],pp.get('text_alt') or '',pp['voted']))
    if tracks_f:tracks_f.write(json.dumps({'f':n+a.frame_offset,'v':[[v['id'],*[round(c,1) for c in v['xy']],v['label']] for v in veh],'p':[[pp['car'],*[round(c,1) for c in pp['box']],round(pp['confidence'],3),pp['text']]+([pp['quality']] if a.sharpness_vote and 'quality' in pp else []) for pp in plates]})+'\n')
    counts['vehicle_instances']+=len(veh);counts['plates']+=len(plates);counts['matched']+=sum(p['matched'] for p in plates)
   if writer is not None:
    items=[]
    for v in veh:
     t=(cars.text(v['id']) if a.vote_window>0 else next((p['text'] for p in plates if p['car']==v['id']),''))
     items.append({'xy':v['xy'],'label':v['label'],'num':numbers.get(v['id']),'text':t})
    draw_frame(frame,items,plates,numbers.total)
   if writer is not None:writer.write(frame)
   n+=1
   if n%30==0:print(f'Processed {n}/{limit} frames in {time.monotonic()-start:.1f}s',flush=True)
 finally:
  cap.release()
  if writer is not None:writer.release()
  if a.audit:a.audit.close()
  if tracks_f:tracks_f.close()
  if a.log_csv:
   import csv;f=open(a.log_csv,'w',newline='');w_=csv.writer(f);w_.writerow(['frame','car_id','track_id','x1','y1','x2','y2','det_conf','text','text_alt','voted']);w_.writerows(logrows);f.close()
 print('Completed:',n,'frames; sampled detections:',counts,'| vehicles numbered:',numbers.total,flush=True)
class PlateVoter:
 """Follow each plate from frame to frame and report its most common reading."""
 def __init__(self,window=15,stride=1,scale=1.0):self.window=window;self.stride=stride;self.scale=scale;self.tracks=[];self.next_id=0
 @staticmethod
 def vote(hist):
  """Pick the most common length, then the most common character at each position."""
  from collections import Counter
  if not hist:return ''
  length=Counter(len(t) for t in hist).most_common(1)[0][0];same=[t for t in hist if len(t)==length]
  return ''.join(Counter(t[i] for t in same).most_common(1)[0][0] for i in range(length))
 def update(self,n,plates):
  from collections import Counter,deque
  used=set()
  for pp in plates:
   x1,y1,x2,y2=pp['box'];cx=(x1+x2)/2;cy=(y1+y2)/2;limit=max(40*self.scale,3*(x2-x1));best=None;bd=limit
   for t in self.tracks:
    if id(t) in used or n-t['f']>3*self.stride:continue
    d=((t['c'][0]-cx)**2+(t['c'][1]-cy)**2)**.5
    if d<bd:best,bd=t,d
   if best is None:
    best={'id':self.next_id,'hist':deque(maxlen=max(1,self.window))};self.next_id+=1;self.tracks.append(best)
   used.add(id(best));best['c']=(cx,cy);best['f']=n
   if pp['text']:best['hist'].append(pp['text'])
   pp['voted']=self.vote(best['hist']) or pp['text'];pp['track']=best['id']
  self.tracks=[t for t in self.tracks if n-t['f']<=30*self.stride]
if __name__=='__main__':main()
