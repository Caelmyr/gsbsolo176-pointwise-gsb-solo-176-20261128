"""Native reflectance reference patches and original metal appearance."""
import numpy as np

from .colour import luminance_from_frame,rgb_lab
from .cover import share
from .etch_overlap import overlap_box,same_grid,saved_box,scoped
from .spatial import read_polygon
from .values import integer,rounded,value_range


def cap_value(params):
    return value_range(params.get("plate_light_limit",.74),"Upper observed surface luminance",.01,1.)


def surface_statistics(luma,available,inside,limit):
    real=inside&available
    levels=luma[real]
    return {"window_pixels":int(inside.sum()),"native_surface_pixels":len(levels),
            "support":share(len(levels),inside.sum()),"bright_plate_pixels":int(np.count_nonzero(levels>limit)),
            "median_light":rounded(np.median(levels),6) if len(levels) else None,
            "native_light_span":rounded(np.ptp(levels),6) if len(levels) else None}


def surface_record(frame,params,box,title,save=False):
    region,outline=scoped(frame.shape,box)
    luma,valid=luminance_from_frame(frame)
    include=region&valid
    limit=cap_value(params)
    report={"title":title,"annotation":outline,"statistics":surface_statistics(luma,valid,region,limit),
            "legend":"Records apparent reflected light only on originally measured plate locations."}
    if save:
        report["guidance"]={"bounds_xyxy":box,"grid":list(frame.shape),"orientation":frame.metadata.orientation,
                           "scale_mm":frame.metadata.mm_per_pixel,"plate_light_limit":limit}
    return report,{"main":np.where(include,luma,np.nan),"support":include,"selection":include&(luma>limit),
                   "uncertain":region&~valid}


def surface_ledger(frame,params):
    return surface_record(frame,params,overlap_box(frame,params),"Plate surface ledger",True)


def surface_repeat(frame,params):
    saved=params.get("surface_finding")
    box=saved_box(frame,saved) if saved is not None else overlap_box(frame,params)
    return surface_record(frame,saved if saved is not None else params,box,"Plate surface repeat")


def surface_bands(frame,params):
    box=overlap_box(frame,params)
    region,outline=scoped(frame.shape,box)
    light,valid=luminance_from_frame(frame)
    step=integer(params.get("band_px",10),"Native plate band depth",1,100)
    cap=cap_value(params)
    x0,y0,x1,y1=box
    bands=[]
    for y in range(y0,y1+1,step):
        end=min(y+step,y1+1)
        patch=np.s_[y:end,x0:x1+1]
        bands.append({"first_native_row":y,"last_native_row":end-1,
                     **surface_statistics(light[patch],valid[patch],region[patch],cap)})
    actual=region&valid
    return {
        "title":"Native metal surface bands","annotation":outline,
        "statistics":{"plate_band_count":len(bands),"total_native_plate_pixels":int(actual.sum())},
        "bands":bands,"legend":"Reads original reflected light and gaps for each detector row group.",
    },{"main":np.where(actual,light,np.nan),"support":actual,"selection":actual&(light>cap)}


def metal_tiles(frame,params):
    outline,region=read_polygon(params.get("points"),frame.shape)
    hidden=region&~frame.valid
    sampled=region&frame.valid
    lab=rgb_lab(frame.rgb)
    cell=integer(params.get("cell_px",14),"Native plate colour cell pitch",3,100)
    field=np.full(frame.shape,np.nan)
    table=[]
    for y in range(0,frame.shape[0],cell):
        for x in range(0,frame.shape[1],cell):
            patch=np.s_[y:y+cell,x:x+cell]
            valid=sampled[patch]
            values=lab[patch][valid]
            if not len(values):
                continue
            median=np.median(values,axis=0)
            field[patch][valid]=median[0]
            table.append({"left_column":x,"top_row":y,"real_values":len(values),"L":rounded(median[0],6),
                          "a":rounded(median[1],6),"b":rounded(median[2],6)})
    return {
        "title":"Photographed plate colour cells","annotation":outline.tolist(),
        "statistics":{"listed_colour_cells":len(table),"original_samples":int(sampled.sum()),
                      "missing_samples":int(hidden.sum())},
        "cells":table,"legend":"Uses the original measured detector values for each observed metal tile.",
    },{"main":field,"support":sampled,"selection":sampled,"uncertain":hidden}


def paired_surface(first,second,params):
    same_grid(first,second)
    outline,scope=read_polygon(params.get("points"),first.shape)
    a,va=luminance_from_frame(first)
    b,vb=luminance_from_frame(second)
    joint=scope&va&vb
    change=np.where(joint,b-a,np.nan)
    cap=value_range(params.get("pair_light_delta",.12),"Observed surface change tolerance",.001,1.)
    changed=joint&(np.abs(change)>cap)
    sample=change[joint]
    return {
        "title":"Paired engraved plate light","annotation":outline.tolist(),
        "statistics":{"paired_plate_pixels":int(joint.sum()),"paired_original_share":share(joint.sum(),scope.sum()),
                      "changed_plate_pixels":int(changed.sum()),"mean_signed_delta":rounded(sample.mean(),6) if len(sample) else None},
        "legend":"Compares actual native reflected light at corresponding observed original sites.",
    },{"main":change,"support":joint,"selection":changed,"uncertain":scope&~joint}
