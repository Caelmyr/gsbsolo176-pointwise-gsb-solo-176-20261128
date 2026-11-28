"""Native local overlap and ordinary width readout for engraved plates."""
import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame
from .cover import share,summaries
from .spatial import image_points,read_polygon,rectangle
from .values import InputError,integer,member,rounded,sequence,value_range

SEAM_MODES=("smooth","groove")
SOURCE_LABELS=("left original","right original")
LEFT_SOURCE,RIGHT_SOURCE=0,1
INF_COST=np.inf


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


def _column_list(params,label,low,high):
    raw=sequence(params.get("candidate_columns"),label,2,1024)
    columns=[]
    for item in raw:
        col=integer(item,label,low,high)
        if columns and col<=columns[-1]:
            raise InputError(f"{label} must be strictly increasing original columns.")
        columns.append(col)
    return columns


def parse_groove_segments(params,box):
    """Three short horizontal spans whose full bright-to-bright evidence must stay left-native."""
    raw=sequence(params.get("groove_segments"),"Groove evidence segments",3,3)
    left,top,right,bottom=box
    segments=[]
    groove_rows=set()
    for entry in raw:
        if not isinstance(entry,dict):
            raise InputError("Give each groove evidence segment as an object with row, start_column and end_column.")
        y=integer(entry.get("row"),"Groove segment row",top,bottom)
        x0=integer(entry.get("start_column"),"Groove segment start dark column",left,right)
        x1=integer(entry.get("end_column"),"Groove segment end dark column",x0,right)
        if x1-x0<1:
            raise InputError("Each groove evidence segment must span at least two original columns.")
        if x0==left or x1>=right:
            raise InputError("Each groove segment needs measured left and right bright images inside the box.")
        segments.append({"row":y,"start_column":x0,"end_column":x1})
        groove_rows.add(y)
    return segments,groove_rows


def seam_request(params,box):
    left,top,right,bottom=box
    if right-left<2:
        raise InputError("The overlap box needs at least three columns to host a seam.")
    mode=member(params.get("seam_mode","smooth"),SEAM_MODES,"Seam selection mode")
    columns=_column_list(params,"Seam candidate columns",left,right-1)
    if columns[0]!=left or columns[-1]!=right-1:
        raise InputError("Seam candidate columns must include the box left edge and the column just inside the box right edge.")
    max_step=integer(params.get("max_seam_step",1),"Maximum adjacent-row seam step",1,max(1,right-left))
    segments=[]
    groove_rows=set()
    if mode=="groove":
        segments,groove_rows=parse_groove_segments(params,box)
    return {"mode":mode,"columns":columns,"max_step":max_step,"segments":segments,"groove_rows":groove_rows}


def plan_seam(left,right,box,request):
    """Choose one original seam column per row from native evidence only.

    The seam column is the last column taken from the left original. Columns up
    to and including it are read from the left view and later columns from the
    right view. Averages of the two originals are never used in a stitched row.
    """
    l,top,r,bottom=box
    rows=np.arange(top,bottom+1)
    a,va=luminance_from_frame(left)
    b,vb=luminance_from_frame(right)
    columns=np.asarray(request["columns"],dtype=int)
    n_rows,n_cols=len(rows),len(columns)
    col_index={col:idx for idx,col in enumerate(columns)}
    step=request["max_step"]
    groove_rows=request["groove_rows"]
    groove_mode=request["mode"]=="groove"

    feasible=np.zeros((n_rows,n_cols),dtype=bool)
    groove_ok=np.zeros((n_rows,n_cols),dtype=bool)
    cost=np.full((n_rows,n_cols),INF_COST,dtype=float)
    edge_left=np.zeros((n_rows,n_cols),dtype=float)
    edge_right=np.zeros((n_rows,n_cols),dtype=float)

    for i,y in enumerate(rows):
        is_groove=groove_mode and y in groove_rows
        row_segments=[seg for seg in request["segments"] if seg["row"]==y] if is_groove else []
        row_seam_floor=max((seg["end_column"] for seg in row_segments),default=l)
        for j,s in enumerate(columns):
            left_span=va[y,l:s+1]
            right_span=vb[y,s+1:r+1]
            if not left_span.all() or (right_span.size and not right_span.all()):
                continue
            # The seam edge always compares two actually measured native values.
            left_edge=float(a[y,s])
            right_edge=float(b[y,s+1])
            edge_left[i,j],edge_right[i,j]=left_edge,right_edge
            feasible[i,j]=True
            if is_groove:
                # Whole segment, including both side bright images, stays left-native.
                kept=s>=row_seam_floor and all(
                    va[seg["row"],seg["start_column"]-1:seg["end_column"]+2].all()
                    for seg in row_segments
                )
                groove_ok[i,j]=kept
                if not kept:
                    continue
            cost[i,j]=abs(left_edge-right_edge)

    if not feasible.any():
        raise InputError("No usable seam: every candidate column is missing a measured original value in the left or right view inside the box.")

    # Dynamic programming: minimum total edge difference with an adjacent-row
    # step limit expressed in original detector columns, not candidate indices.
    # A cell only becomes reachable when it has a reachable predecessor, so the
    # parent chain and the finite dp entries always stay consistent.
    dp=np.where(feasible,cost,INF_COST).astype(float)
    parent=np.full((n_rows,n_cols),-1,dtype=int)
    for i in range(1,n_rows):
        for j in range(n_cols):
            if not feasible[i,j]:
                continue
            reachable=[
                k for k in range(n_cols)
                if np.isfinite(dp[i-1,k]) and abs(int(columns[j])-int(columns[k]))<=step
            ]
            if not reachable:
                dp[i,j]=INF_COST
                continue
            local=min(reachable,key=lambda k:dp[i-1,k])
            parent[i,j]=local
            dp[i,j]=cost[i,j]+dp[i-1,local]
        if not np.isfinite(dp[i]).any():
            if groove_mode and not groove_ok[i].any():
                raise InputError("No usable seam: the groove segments cannot be kept entirely on measured left-original bright and dark images.")
            if not feasible[i].any():
                raise InputError("No usable seam: an overlap row has no measured original left and right values for any candidate seam column.")
            raise InputError("No usable seam: the one-column step limit cannot connect native seam choices between adjacent rows.")

    if not np.isfinite(dp[-1]).any():
        if groove_mode and not groove_ok.any():
            raise InputError("No usable seam: the groove segments cannot be kept entirely on measured left-original bright and dark images.")
        raise InputError("No usable seam: the one-column step limit cannot connect native seam choices between adjacent rows.")

    chosen=[int(np.argmin(dp[-1]))]
    for i in range(n_rows-1,0,-1):
        previous=parent[i,chosen[-1]]
        if previous<0:
            raise InputError("No usable seam: the one-column step limit cannot connect native seam choices between adjacent rows.")
        chosen.append(int(previous))
    chosen.reverse()
    seam_columns=[int(columns[j]) for j in chosen]
    # Defensive proof: every back-tracked transition obeyed the column step limit.
    for upper,lower in zip(seam_columns,seam_columns[1:]):
        if abs(lower-upper)>step:
            raise InputError("No usable seam: the one-column step limit cannot connect native seam choices between adjacent rows.")

    rows_out=[]
    total=0.0
    for i,(y,s) in enumerate(zip(rows,seam_columns,strict=True)):
        j=col_index[s]
        delta=round(float(abs(edge_left[i,j]-edge_right[i,j])),6)
        total+=delta
        rows_out.append({
            "original_row":int(y),
            "seam_column":int(s),
            "left_original_columns":[l,s],
            "right_original_columns":[s+1,r] if s+1<=r else [r+1,r],
            "left_native":int(va[y,l:s+1].sum()),
            "right_native":int(vb[y,s+1:r+1].sum()),
            "seam_edge_light_difference":delta,
            "groove_left_evidence":bool(groove_ok[i,j]) if groove_mode and y in groove_rows else None,
        })

    # Diagnostic detail for the requested purpose when no complete path exists.
    shortfalls=[]
    missing_edges=int((~feasible).sum())
    if missing_edges:
        shortfalls.append({"kind":"unmeasured_native_edge","row_column_options":missing_edges})
    if groove_mode:
        blocked=int(np.count_nonzero(feasible&~groove_ok))
        if blocked:
            shortfalls.append({"kind":"groove_segment_not_left_native","row_column_options":blocked})
    reachable=np.isfinite(dp)
    unreachable=int(np.count_nonzero(feasible&~reachable))
    if unreachable:
        shortfalls.append({"kind":"step_limit_unreachable","row_column_options":unreachable})

    return {
        "mode":request["mode"],
        "candidate_columns":[int(c) for c in columns],
        "max_seam_step":step,
        "groove_segments":request["segments"],
        "seam_columns":seam_columns,
        "seam_rows":rows_out,
        "total_edge_difference":round(total,6),
        "shortfalls":shortfalls,
    }


def stitch_mosaic(left,right,box,seam_columns):
    """Build the box mosaic strictly from native left/right originals."""
    l,top,r,bottom=box
    a,va=luminance_from_frame(left)
    b,vb=luminance_from_frame(right)
    h,w=left.shape
    main=np.full((h,w),np.nan,dtype=float)
    support=np.zeros((h,w),dtype=bool)
    from_left=np.zeros((h,w),dtype=bool)
    from_right=np.zeros((h,w),dtype=bool)
    seam_edge=np.zeros((h,w),dtype=bool)
    for y,s in zip(range(top,bottom+1),seam_columns,strict=True):
        main[y,l:s+1]=a[y,l:s+1]
        from_left[y,l:s+1]=True
        support[y,l:s+1]|=va[y,l:s+1]
        if s+1<=r:
            main[y,s+1:r+1]=b[y,s+1:r+1]
            from_right[y,s+1:r+1]=True
            support[y,s+1:r+1]|=vb[y,s+1:r+1]
            seam_edge[y,s]=True
            seam_edge[y,s+1]=True
    main[~support]=np.nan
    return main,support,from_left,from_right,seam_edge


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
    tolerance=value_range(params.get("overlap_difference",.12),"Flagged overlap light difference",.001,1.)
    disputes=np.zeros(left.shape,dtype=bool)
    shared=np.abs(a[both]-b[both])
    disputes[both]=shared>tolerance

    if "seam_mode" in params or "candidate_columns" in params or "groove_segments" in params:
        request=seam_request(params,box)
        plan=plan_seam(left,right,box,request)
        main,support,from_left,from_right,seam_edge=stitch_mosaic(left,right,box,plan["seam_columns"])
        coverage=row_coverage(box,first,second,both,disputes)
        by_row={row["original_row"]:row for row in coverage}
        seam_rows=[]
        for item in plan["seam_rows"]:
            entry=dict(item)
            entry.update({
                "paired_native":by_row[item["original_row"]]["paired_native"],
                "unmeasured_by_either":by_row[item["original_row"]]["unmeasured_by_either"],
                "flagged_pair_jumps":by_row[item["original_row"]]["flagged_pair_jumps"],
            })
            seam_rows.append(entry)
        groove_mode=request["mode"]=="groove"
        return {
            "title":"Plate overlap ledger","annotation":corners,
            "statistics":{"expected_overlap_pixels":int(region.sum()),"original_left_pixels":int(first.sum()),
                          "original_right_pixels":int(second.sum()),"paired_original_pixels":int(both.sum()),
                          "covered_pixels":int(support.sum()),"flagged_pairs":int(disputes.sum()),
                          "mean_pair_jump":rounded(shared.mean(),6) if len(shared) else None,
                          "seam_rows":len(seam_rows),
                          "seam_pixels_from_left":int(from_left.sum()),
                          "seam_pixels_from_right":int(from_right.sum()),
                          "seam_total_edge_difference":plan["total_edge_difference"],
                          "groove_segments_left_native":len(request["segments"]) if groove_mode else None},
            "seam_rows":seam_rows,
            "seam_diagnostics":plan["shortfalls"],
            "groove_segments":request["segments"],
            "original_row_support":coverage,
            "guidance":{"bounds_xyxy":box,"grid":list(left.shape),"orientation":left.metadata.orientation,
                       "scale_mm":left.metadata.mm_per_pixel,"overlap_difference":tolerance,
                       "seam_mode":request["mode"],"candidate_columns":request["columns"],
                       "max_seam_step":request["max_step"],"seam_columns":plan["seam_columns"],
                       "groove_segments":request["segments"]},
            "decision":{"usable":True,
                        "reason":"Stitched only from actually measured native columns; no paired values were averaged."},
            "legend":("Keeps every groove segment on measured left-original bright and dark images, then minimises the seam edge light difference."
                      if groove_mode else
                      "Chooses one native seam column per row and minimises the total absolute light difference across the seam edges without averaging originals."),
        },{"main":main,"support":support,"selection":seam_edge,"left_native":from_left,
           "right_native":from_right,"edge":disputes,"uncertain":region&~support}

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


def width_report(frame,light,native,parameters,title,*,labels=None,sources=None):
    left,right,y=transect_bounds(frame,parameters)
    limit=value_range(parameters.get("dark_limit",.3),"Maximum groove linear light",.005,.95)
    read=native[y,left:right+1]
    values=light[y,left:right+1]
    label_at=(lambda idx: int(sources[y,left+idx]) if sources is not None else LEFT_SOURCE)
    name_at=(lambda idx: (SOURCE_LABELS[label_at(idx)] if labels is not None else "the original photo"))
    darkness=read&(values<=limit)
    successor=np.diff(np.r_[False,darkness,False].astype(int))
    choices=[]
    confirmed_runs=[]
    unconfirmed_dark=np.zeros(len(read),dtype=bool)
    for lo,hi in zip(np.where(successor==1)[0],np.where(successor==-1)[0],strict=True):
        if not (lo>=1 and hi<len(read) and read[lo-1] and read[hi]):
            unconfirmed_dark[lo:hi]=True
            continue
        run_ids=set(label_at(k) for k in range(lo-1,hi+1))
        single_source=len(run_ids)==1
        apparent=int(hi-lo)
        entry={"left_dark":int(left+lo),"right_dark":int(left+hi-1),
               "left_bright":int(left+lo-1),"right_bright":int(left+hi),
               "dark_pixels":apparent,
               "apparent_width_mm":rounded(apparent*frame.metadata.mm_per_pixel,6),
               "single_source":single_source,
               "evidence_source":name_at(lo) if single_source else "left original + right original",
               "original_row":int(y),
               "confirmed_width_mm":(rounded(apparent*frame.metadata.mm_per_pixel,6) if single_source else None),
               "cross_source_rows":[int(y)] if not single_source else [],
               "missing_evidence_columns":[int(left+k) for k in range(lo-1,hi+1) if not read[k]]}
        choices.append(entry)
        if single_source:
            confirmed_runs.append(entry)
        else:
            unconfirmed_dark[lo:hi]=True
    widest=max(confirmed_runs,key=lambda item:item["dark_pixels"]) if confirmed_runs else None

    # Dark detector sites missing a native measurement cannot support a width either.
    unmeasured_dark=(values<=limit)&~read
    unconfirmed_dark|=unmeasured_dark

    scope=np.zeros(frame.shape,dtype=bool)
    scope[y,left:right+1]=True
    measured=scope&native
    marked=np.zeros(frame.shape,dtype=bool)
    marked[y,left:right+1]=darkness
    uncertain=np.zeros(frame.shape,dtype=bool)
    uncertain[y,left:right+1]=unconfirmed_dark
    cross_source=np.zeros(frame.shape,dtype=bool)
    if sources is not None:
        row_sources=sources[y,left:right+1]
        changes=np.flatnonzero(np.diff(row_sources.astype(int))!=0)
        for change in changes:
            for col in (left+change,left+change+1):
                if read[col-left]:
                    cross_source[y,col]=True
    profile_source=[name_at(k) if read[k] else None for k in range(len(read))]
    confirmed_count=len(confirmed_runs)
    return {
        "title":title,"annotation":[[left,y],[right,y]],
        "statistics":{"native_transect_pixels":int(read.sum()),"expected_transect_pixels":len(read),
                      "original_coverage":share(read.sum(),len(read)),
                      "listed_runs":len(choices),"confirmed_single_source_runs":confirmed_count,
                      "cross_source_runs":len(choices)-confirmed_count,
                      "widest_dark_pixels":widest["dark_pixels"] if widest else None,
                      "widest_confirmed_mm":widest["confirmed_width_mm"] if widest else None},
        "grooves":choices,
        "profile":{"original_column":list(range(left,right+1)),
                   "luminance":[rounded(value,6) if keep else None for value,keep in zip(values,read,strict=True)],
                   "evidence_source":profile_source},
        "decision":{"usable":confirmed_count>0,
                    "reason":("Groove width is confirmed on bright and dark images measured in one original photograph."
                              if confirmed_count else
                              "No groove can be confirmed: each visible dark run crosses the two originals or lacks a measured native bright or dark image.")},
        "legend":"Confirms groove width only when both bright edges and every dark pixel are native values from one original photograph.",
    },{"main":np.where(measured,light,np.nan),"support":measured,"selection":marked,
       "uncertain":(scope&~native)|uncertain,"cross_source":cross_source}


def native_width(frame,params):
    light,native=luminance_from_frame(frame)
    return width_report(frame,light,native,params,"Original groove width")


def _stitch_from_guide(left,right,guide,box):
    l,top,r,bottom=box
    saved_columns=guide.get("seam_columns")
    if not saved_columns:
        _,_,_,_,_,seen,combined,_,_=average_overlap(left,right,box)
        return combined,seen,None
    if len(saved_columns)!=bottom-top+1:
        raise InputError("The saved seam does not match the number of rows in the saved overlap box.")
    main,support,from_left,from_right,_=stitch_mosaic(left,right,box,[int(c) for c in saved_columns])
    sources=np.full(left.shape,LEFT_SOURCE,dtype=np.int8)
    sources[from_right]=RIGHT_SOURCE
    return main,support,sources


def overlap_width(left,right,params):
    guide=params.get("plate_finding")
    if guide is None:
        x0,x1,y=transect_bounds(left,params)
        box=[x0,y,x1,y]
    else:
        box=saved_box(left,guide)
    if guide is not None and guide.get("seam_columns"):
        main,support,sources=_stitch_from_guide(left,right,guide,box)
        return width_report(left,main,support,params,"Groove width review",
                            labels=SOURCE_LABELS,sources=sources)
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
