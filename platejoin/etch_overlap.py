"""Native local overlap and ordinary width readout for engraved plates."""
import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame
from .cover import share,summaries
from .spatial import image_points,read_polygon,rectangle
from .values import InputError,integer,rounded,sequence,value_range


def same_grid(left,right):
    if left.shape!=right.shape or left.metadata.orientation!=right.metadata.orientation:
        raise InputError("Use two plate details already aligned to the same detector grid.")
    if abs(left.metadata.mm_per_pixel/right.metadata.mm_per_pixel-1)>.005:
        raise InputError("Aligned plate details must share the recorded detector spacing.")


def overlap_box(frame,params):
    h,w=frame.shape
    ys,xs=rectangle(params.get("points") or [[w*.29,h*.36],[w*.69,h*.73]],frame.shape)
    return [int(xs.start),int(ys.start),int(xs.stop)-1,int(ys.stop)-1]


def scoped(shape,box):
    left,top,right,bottom=box
    support=np.zeros(shape,dtype=bool)
    support[top:bottom+1,left:right+1]=True
    return support,[[left,top],[right,top],[right,bottom],[left,bottom]]


def saved_box(frame,saved):
    if saved.get("grid")!=list(frame.shape) or saved.get("orientation")!=frame.metadata.orientation:
        raise InputError("Choose the detector grid of the stored overlap.")
    h,w=frame.shape
    a,b,c,d=sequence(saved.get("bounds_xyxy"),"Original overlap box",4,4)
    left,top=integer(a,"Left original column",0,w-1),integer(b,"Top original row",0,h-1)
    return [left,top,integer(c,"Right original column",left,w-1),integer(d,"Bottom original row",top,h-1)]


def average_overlap(left,right,box):
    same_grid(left,right)
    region,corners=scoped(left.shape,box)
    a,va=luminance_from_frame(left)
    b,vb=luminance_from_frame(right)
    first=region&va
    second=region&vb
    both=first&second
    seen=first|second
    measured=np.where(both,(a+b)/2,np.where(first,a,np.where(second,b,np.nan)))
    return region,corners,first,second,both,seen,measured,a,b


def row_coverage(box,first,second,both,differences):
    left,top,right,bottom=box
    rows=[]
    for y in range(top,bottom+1):
        span=np.s_[y,left:right+1]
        repeatable=int(both[span].sum())
        seen=first[span]|second[span]
        rows.append({"original_row":y,
                     "left_native":int(first[span].sum()),
                     "right_native":int(second[span].sum()),
                     "paired_native":repeatable,
                     "unmeasured_by_either":int(len(seen)-seen.sum()),
                     "flagged_pair_jumps":int(differences[span].sum())})
    return rows

def overlap_ledger(left,right,params):
    box=overlap_box(left,params)
    region,corners,first,second,both,seen,combined,a,b=average_overlap(left,right,box)
    shared=np.abs(a[both]-b[both])
    disputes=np.zeros(left.shape,dtype=bool)
    tolerance=value_range(params.get("overlap_difference",.12),"Flagged overlap light difference",.001,1.)
    disputes[both]=shared>tolerance
    return {
        "title":"Plate overlap ledger","annotation":corners,
        "statistics":{"expected_overlap_pixels":int(region.sum()),"original_left_pixels":int(first.sum()),
                      "original_right_pixels":int(second.sum()),"paired_original_pixels":int(both.sum()),
                      "covered_pixels":int(seen.sum()),"flagged_pairs":int(disputes.sum()),
                      "mean_pair_jump":rounded(shared.mean(),6) if len(shared) else None},
        "original_row_support":row_coverage(box,first,second,both,disputes),
        "guidance":{"bounds_xyxy":box,"grid":list(left.shape),"orientation":left.metadata.orientation,
                    "scale_mm":left.metadata.mm_per_pixel,"overlap_difference":tolerance},
        "legend":"Reads the originally supported overlap, averaging where both plate views have a native value.",
    },{"main":combined,"support":seen,"selection":both,"uncertain":region & ~seen,"edge":disputes}


def transect_bounds(frame,params):
    h,w=frame.shape
    raw=params.get("points") or [[w*.36,h*.55],[w*.72,h*.55]]
    a,b=np.rint(image_points(raw,frame.shape,"Groove sample row ends",2,2)).astype(int).tolist()
    if a[1]!=b[1] or a[0]==b[0]:
        raise InputError("Mark two positions on one native detector row.")
    x0,x1=sorted((a[0],b[0]))
    return x0,x1,a[1]


def width_report(frame,light,native,parameters,title):
    left,right,y=transect_bounds(frame,parameters)
    limit=value_range(parameters.get("dark_limit",.3),"Maximum groove linear light",.005,.95)
    read=native[y,left:right+1]
    values=light[y,left:right+1]
    darkness=read&(values<=limit)
    successor=np.diff(np.r_[False,darkness,False].astype(int))
    choices=[]
    for lo,hi in zip(np.where(successor==1)[0],np.where(successor==-1)[0],strict=True):
        if lo>=1 and hi<len(read) and read[lo-1] and read[hi]:
            choices.append({"left_dark":int(left+lo),"right_dark":int(left+hi-1),
                "left_bright":int(left+lo-1),"right_bright":int(left+hi),
                "dark_pixels":int(hi-lo),"counted_width_mm":rounded((hi-lo)*frame.metadata.mm_per_pixel,6)})
    widest=max(choices,key=lambda item:item["dark_pixels"]) if choices else None
    scope=np.zeros(frame.shape,dtype=bool)
    scope[y,left:right+1]=True
    measured=scope&native
    marked=np.zeros(frame.shape,dtype=bool)
    marked[y,left:right+1]=darkness
    return {
        "title":title,"annotation":[[left,y],[right,y]],
        "statistics":{"native_transect_pixels":int(read.sum()),"expected_transect_pixels":len(read),
                      "original_coverage":share(read.sum(),len(read)),
                      "listed_runs":len(choices),"widest_dark_pixels":widest["dark_pixels"] if widest else None,
                      "widest_mm":widest["counted_width_mm"] if widest else None},
        "grooves":choices,
        "profile":{"original_column":list(range(left,right+1)),
                   "luminance":[rounded(value,6) if keep else None for value,keep in zip(values,read,strict=True)]},
        "legend":"Measures a visible dark run when an adjacent measured light pixel exists on each side.",
    },{"main":np.where(measured,light,np.nan),"support":measured,"selection":marked,"uncertain":scope&~native}


def native_width(frame,params):
    light,native=luminance_from_frame(frame)
    return width_report(frame,light,native,params,"Original groove width")


def overlap_width(left,right,params):
    guide=params.get("plate_finding")
    if guide is None:
        x0,x1,y=transect_bounds(left,params)
        box=[x0,y,x1,y]
    else:
        box=saved_box(left,guide)
    _,_,_,_,_,seen,combined,_,_=average_overlap(left,right,box)
    return width_report(left,combined,seen,params,"Groove width review")


def ink_regions(frame,params):
    outline,scope=read_polygon(params.get("points"),frame.shape)
    light,valid=luminance_from_frame(frame)
    real=scope&valid
    dark=real&(light<=value_range(params.get("dark_limit",.3),"Maximum etched mark light",.001,.95))
    groups,count=label(dark)
    floor=integer(params.get("minimum_pixels",5),"Minimum original etched group",1,16000)
    table=summaries(groups,light,frame.metadata.mm_per_pixel,floor,90)
    marked=np.isin(groups,[r["patch"] for r in table])
    return {
        "title":"Native engraved groups","annotation":outline.tolist(),
        "statistics":{"original_dark_pixels":int(dark.sum()),"all_dark_groups":count,
                      "listed_dark_groups":len(table),"native_scope_pixels":int(real.sum())},
        "components":table,"legend":"Groups dark recorded metal features on visual support without merging exposures.",
    },{"main":np.where(real,light,np.nan),"support":real,"selection":marked,"uncertain":scope&~valid}
