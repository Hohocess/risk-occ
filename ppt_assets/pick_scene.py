import json, base64, io, os, urllib.request
from PIL import Image
BASE='http://127.0.0.1:8901'
SCENE='syn_ped_lane'
OUT='ppt_assets/pick2'; os.makedirs(OUT, exist_ok=True)
def post(scene, tok):
    req=urllib.request.Request(BASE+'/api/process', data=json.dumps({'scene':scene,'tok':tok}).encode(), headers={'Content-Type':'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=30))
def dec(b64str):
    if not b64str: return None
    b=b64str.split(',',1)[1] if b64str.startswith('data:') else b64str
    return Image.open(io.BytesIO(base64.b64decode(b))).convert('RGB')
best=None
for i in range(17):
    tok=f'{SCENE}_{i:03d}'
    r=post(SCENE,tok)
    pm=r.get('pred_max',0)
    if best is None or pm>best[1]: best=(tok,pm,r)
tok,pm,r=best
names={'input':'原图_input','bev_depth':'lss处理图_bev','pred':'风险图_pred','gt':'风险GT','sem_tex_gt':'贴图渲染_render'}
saved={}
for k,fn in names.items():
    im=dec(r.get(k))
    if im:
        p=os.path.join(OUT, fn+'.png'); im.save(p); saved[k]=im.size
print('scene',SCENE,'best_tok',tok,'pred_max',round(pm,4),'ms',round(r.get('ms',0),1))
print('saved',json.dumps(saved))
print('keys',sorted(r.keys()))