"""Check new whole-frame labels against independent, native RGB-D mask observations."""
from contextlib import closing

import numpy as np

from natural_semantics import normalized
from observed_color_guard import coordinates, rgb
from observed_semantic_surface import digest, mask_rows
from render_observed_camera import AlignedSensor
from retain_witnessed_doors import estimated_poses

APERTURES={"door","curtain","showercurtain","window"}
BROAD={"wall","floor","ceiling","unknown","unlabeled","otherfurniture"}


def veto_evidence(aperture, named, color_named, observed):
    # An explicit aperture observation is a reason to keep the established map.
    # A concrete prior object needs both repeated and photometrically supported masks.
    return aperture | ((named>=2) & (color_named>=1) & (2*named>=observed))


def check_scene_objects(native, refined, sem, classes, overlay, native_classes, mask_dir,
                        native_index, sensor, trajectory, primary, secondary):
    ix=overlay["index"]
    details={"proposed_points":len(ix),"vetoed_points":0}
    if not len(ix) or mask_dir is None:
        return overlay,details
    if not np.all(np.diff(ix)>0):raise ValueError("Scene object changes must be in strict vertex order")
    native_codes={normalized(v):int(k) for k,v in native_classes.items()}
    prior_names={int(k):normalized(v) for k,v in classes.items()}
    old=np.array([native_codes.get(prior_names[int(k)],-1) if prior_names[int(k)] not in BROAD else -1
                  for k in sem[ix]],dtype="i4")
    aperture_codes=[native_codes[t] for t in APERTURES if t in native_codes]
    window=native_codes.get("window",-1)
    before=ix<len(native);n=int(before.sum())
    views=[(0,coordinates(refined[ix[:n]] if primary else native[ix[:n]]),estimated_poses(primary or trajectory)[0])]
    if secondary and n<len(ix):
        views.append((n,coordinates(refined[ix[n:]]),estimated_poses(secondary)[0]))
    colors=rgb(refined[ix]).astype("i2")
    aperture=np.zeros(len(ix),bool)
    aperture[:n]=np.isin(native["semantic_id"][ix[:n]],aperture_codes)
    named=np.zeros(len(ix),"i4");photo=np.zeros_like(named);total=np.zeros_like(named)
    rows=mask_rows(mask_dir,native_index)
    prev=-100
    with closing(AlignedSensor(sensor)) as camera:
        h,w=camera.shape
        for row in rows:
            fid=int(row["frame_id"])
            if fid-prev<5:continue
            prev=fid
            path=mask_dir/"frames"/f"{fid:06d}.npz"
            if digest(path)!=row["mask_sha256"]:raise ValueError("Original SAM mask changed")
            with np.load(path) as z:
                label,confidence=camera.align_mask(z["semantic"],z["confidence"])
            trusted=np.zeros((h,w),bool)
            mid=label[1:-1,1:-1]
            trusted[1:-1,1:-1]=((mid>0)&(mid==label[:-2,1:-1])&(mid==label[2:,1:-1])&
                (mid==label[1:-1,:-2])&(mid==label[1:-1,2:])&(confidence[1:-1,1:-1]>=.70))
            depth=camera.depth(fid)
            image=camera.color(fid)
            for offset,points,poses in views:
                if fid not in poses or not len(points):continue
                pose=poses[fid]
                xyz=(points-pose[:3,3])@pose[:3,:3]
                z=xyz[:,2]
                u=np.rint(camera.k[0,0]*xyz[:,0]/np.maximum(z,.15)+camera.k[0,2]).astype("i4")
                v=np.rint(camera.k[1,1]*xyz[:,1]/np.maximum(z,.15)+camera.k[1,2]).astype("i4")
                inside=np.flatnonzero((z>.2)&(z<6)&(u>=1)&(u<w-1)&(v>=1)&(v<h-1))
                j=inside[trusted[v[inside],u[inside]]]
                dep=depth[v[j],u[j]]*.001
                lab=label[v[j],u[j]]
                close=np.abs(dep-z[j])<=.04+.008*z[j]
                # Glass can return depth on the background or have no return.
                # A foreground surface measurably in front of the glass stays eligible.
                glass=(lab==window)&((dep==0)|(z[j]>=dep-.10-.015*z[j]))
                aperture[offset+j[glass|(close&np.isin(lab,aperture_codes))]]=True
                k=j[close];loc=offset+k
                agrees=lab[close]==old[loc]
                total[loc]+=1
                named[loc[agrees]]+=1
                cgood=np.abs(image[v[k],u[k]].astype("i2")-colors[loc]).mean(axis=1)<=30
                photo[loc[agrees&cgood]]+=1
    no=veto_evidence(aperture,named,photo,total)
    details.update(vetoed_points=int(no.sum()),aperture_points=int(aperture.sum()),
                   concrete_prior_points=int((no&~aperture).sum()))
    return {k:v[~no] for k,v in overlay.items()},details
