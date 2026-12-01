"""Procedural engraved workshop plate with independently masked reflected views."""
from datetime import datetime,timedelta,timezone

import numpy as np
from PIL import Image, ImageDraw

from .frame import Frame,Scene
from .stencil import DARK_LIMIT

WIDTH,HEIGHT=466,288
TRAINING_SOURCE="platejoin-engraved-m2-v1"
TRAINING_LABEL="M-2 · Synthetic engraved plate"

STENCIL_WINDOW=(152,61,175,70)
STENCIL_BRIDGES=((154,62),(153,64),(170,62),(168,64))
STENCIL_FIXTURES=(
    {"name":"upper fixture","hidden_cells":((154,62),(170,62))},
    {"name":"side fixture","hidden_cells":((153,64),(168,64))},
)


def engraved_view(index):
    y,x=np.indices((HEIGHT,WIDTH))
    face=(x>=32)&(x<=436)&(y>=37)&(y<=253)
    image=np.zeros((HEIGHT,WIDTH,3))+[82,79,77]
    base=5.5*np.cos(y/14)+2.1*np.sin(y/2.2+x/11)+3.4*np.cos((x+index*7)/51)
    image[face]=[172,166,154]
    image[face]+=base[face,None]
    outline=face&((x<=37)|(x>=431)|(y<=42)|(y>=248))
    image[outline]=[117,119,115]
    for cx,cy in ((53,57),(411,61),(51,231),(415,229)):
        disk=(x-cx)**2+(y-cy)**2<=10**2
        image[disk]=[105,110,114]
        centre=(x-cx)**2+(y-cy)**2<=4**2
        image[centre]=[60,66,70]
    inset=(x>=87)&(x<=393)&(y>=99)&(y<=204)
    image[inset]+=[9,6,2]
    for j,base_x in enumerate((130,220,312)):
        neck=base_x+2.8*np.sin((y-114)/29+j)
        groove=(y>=119)&(y<=187)&(abs(x-neck)<3.2)
        image[groove]=[64,65,63]
        glow_edge=(y>=119)&(y<=187)&(abs(x-neck-3.9)<.8)
        image[glow_edge]=[207,199,186]
    redkey=face&(x>365)&(x<396)&(y>204)&(y<213)
    image[redkey]=[151,103,70]
    for cx,colour in ((63,[57,111,160]),(413,[180,96,53]),(370,[109,154,136])):
        patch=(abs(x-cx)<10)&(y>=24)&(y<=35)
        image[patch]=colour
    brightness=12*np.clip((x-173)/194,0,1) if index==1 else np.zeros_like(x)
    image[face]+=brightness[face,None]
    photo=Image.fromarray(np.rint(np.clip(image,0,255)).astype(np.uint8))
    draw=ImageDraw.Draw(photo)
    draw.text((83,60),"M-2   ENGRAVED COMPONENT", fill=(46,53,55))
    draw.text((98,211),"01            02            03",fill=(68,75,78))
    return np.asarray(photo)


def backlit_view(kind):
    """Back lighting of the cut template: bright cells are open holes, dark cells stay solid."""
    from .colour import rgb_luma
    reflected = rgb_luma(engraved_view(0))
    x0,y0,x1,y1 = STENCIL_WINDOW
    solid,hole = 40,220
    image=np.full((HEIGHT,WIDTH,3),hole,dtype=np.uint8)
    native=np.ones((HEIGHT,WIDTH),dtype=bool)
    dark=reflected<=DARK_LIMIT
    border=np.zeros((HEIGHT,WIDTH),dtype=bool)
    border[[y0,y1],x0:x1+1]=True
    border[y0:y1+1,[x0,x1]]=True
    plan_params={
        "points":[[x0,y0],[x1,y1]],
        "dark_limit":DARK_LIMIT,
        "bridge_cells":[list(cell) for cell in STENCIL_BRIDGES],
        "fixtures":[{"name":item["name"],"hidden_cells":[list(cell) for cell in item["hidden_cells"]]}
                    for item in STENCIL_FIXTURES],
    }
    # Retained material: original light cells, the border, and the bridges the selected sheet keeps.
    kept={tuple(cell) for cell in _planned_bridge_cells(plan_params)}
    retained=(~dark)|border
    for x,y in kept:
        retained[y,x]=True
    image[retained]=solid
    if kind=="defect":
        # Mis-cut an original light cell inside the left heart and leave an unregistered stroke blocked.
        image[65,156]=hole
        image[64,158]=solid
    return image,native


def _planned_bridge_cells(plan_params):
    from .stencil import stencil_ledger
    native=np.ones((HEIGHT,WIDTH),dtype=bool)
    meta=Scene.read({"name":"planner","orientation":"upright","light_mode":"reflected",
        "instrument":"Synthetic two-view plate rig","specimen_kind":"plate-left",
        "specimen_part":"engraved-zone","mm_per_pixel":.025},synthetic=True)
    report,_=stencil_ledger(Frame(engraved_view(0),native,meta),plan_params)
    return report["guidance"]["kept_bridge_cells"]


def survey_frames():
    start=datetime(2026,11,28,9,00,tzinfo=timezone.utc)
    titles=("M-2 · Left original","M-2 · Right original","M-2 · Alternate detail","M-2 · Surface reference")
    output=[]
    for i,title in enumerate(titles):
        native=np.ones((HEIGHT,WIDTH),dtype=bool)
        if i in (0,1):
            native[141+i*4:146+i*4,250+i*11:257+i*11]=False
        meta=Scene.read({"name":title,"captured_at":(start+timedelta(minutes=i*5)).isoformat(),
            "orientation":"upright","light_mode":"reflected","instrument":"Synthetic two-view plate rig",
            "specimen_kind":"plate-left" if i==0 else "plate-right" if i<3 else "finish-reference",
            "specimen_part":"engraved-zone" if i<3 else "finish-patch","mm_per_pixel":.025,
            "notes":"Procedural images already registered on the same native detector raster."},synthetic=True)
        output.append(Frame(engraved_view(i),native,meta))
    for j,(tag,kind) in enumerate((("M-2 · Back photo · as cut","correct"),
                                   ("M-2 · Back photo · workshop defect","defect"))):
        rgb,native=backlit_view(kind)
        meta=Scene.read({"name":tag,"captured_at":(start+timedelta(minutes=20+j*5)).isoformat(),
            "orientation":"upright","light_mode":"transmitted","instrument":"Synthetic back-light bench",
            "specimen_kind":"plate-left","specimen_part":"engraved-zone","mm_per_pixel":.025,
            "notes":"Same detector raster as the reflected originals; bright cells are open cut holes."},synthetic=True)
        output.append(Frame(rgb,native,meta))
    return output
