"""Find real train views of an object and render its first-intersection mask."""
from pathlib import Path

import cv2
import numpy as np

from gate3_vote import camera_of, preflight_frames, read_frame_table


def image_points(xyz, cam, opts):
    """Project only plausible forward rays, before the lens polynomial folds over."""
    c, r, mat, d, size = cam
    q = (xyz-c) @ r.T
    valid = (q[:, 2] > opts['near_m']) & np.all(
        np.abs(q[:, :2]) < q[:, 2:]*size/(2*np.diag(mat)[:2])*opts['max_radius_factor'], axis=1)
    uv = np.full((len(q), 2), -1.)
    if valid.any():
        uv[valid] = cv2.projectPoints(q[valid], np.zeros(3), np.zeros(3), mat, d)[0][:, 0]
    return uv, valid & np.all((uv >= 0) & (uv < size), axis=1)


class ViewFinder:
    def __init__(self, v, f, frames, poses, tag, root, opts):
        self.root, self.opts = Path(root), opts
        self.v, self.f = v, f
        rows = read_frame_table(frames)
        _, selected = preflight_frames(rows, {tag: poses}, tag)
        self.cams = []
        for row, name, entry in selected:
            gi = int(row['global_index'])
            path = Path(row['relative_path'])
            if (gi % 5 == 0 or path.is_absolute() or '..' in path.parts
                    or path.name != name or path.as_posix() != row['flight']+'/'+row['filename']):
                raise ValueError(f'invalid training frame identity: {gi}')
            k, d, wh = camera_of(entry, poses)
            mat = np.array([[k[0],0,k[2]], [0,k[1],k[3]], [0.,0.,1.]])
            self.cams.append((gi, path, (np.asarray(entry['C']), np.asarray(entry['R_wc']),
                                         mat, d, np.array(wh))))
        import open3d as o3d
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(v.astype(np.float32), f.astype(np.uint32))
        self.centers = np.stack([cam[0] for _,_,cam in self.cams])
        self.rot = np.stack([cam[1] for _,_,cam in self.cams])
        self.fov = np.stack([cam[-1]/(2*np.diag(cam[2])[:2]) for _,_,cam in self.cams])

    def rank(self, ids):
        # Approximate visibility at a deterministic sample of area-weighted centroids.
        tri = self.v[self.f[ids]]
        cen = tri.mean(axis=1)
        norm = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
        area = np.linalg.norm(norm, axis=1)
        sample = np.unique(np.searchsorted(np.cumsum(area, dtype=float),
                            (np.arange(self.opts['triangle_samples'])+.5)
                            *area.sum(dtype=float)/self.opts['triangle_samples']))
        p = cen[sample].astype(np.float64)
        n = norm[sample]/area[sample,None]
        candidates = np.zeros(len(self.cams), bool)
        for point in p:
            q = np.einsum('nij,nj->ni', self.rot, point-self.centers)
            candidates |= (q[:,2] > self.opts['near_m']) & np.all(
                np.abs(q[:,:2]) < self.fov*q[:,2:]*self.opts['max_radius_factor'], axis=1)
        projections = []
        for i in np.flatnonzero(candidates):
            cam = self.cams[i][2]
            uv, valid = image_points(p, cam, self.opts)
            if not valid.any():
                continue
            vec = p-cam[0]
            dist = np.linalg.norm(vec, axis=1)
            inc = np.abs((vec*n).sum(1))/np.maximum(self.opts['near_m'], dist)
            score = valid*inc/np.maximum(self.opts['near_m'],dist)**2
            projections.append((float(score.sum()), int(i), score, vec))
        winners = []
        for upper, i, score, vec in sorted(projections, reverse=True):
            # Rank by visible projected area. Occluded candidates do not consume the budget.
            if (len(winners) >= self.opts['ranked_cameras']
                    and upper < sorted(winners,reverse=True)[self.opts['ranked_cameras']-1][0]):
                break
            rays = np.column_stack((np.broadcast_to(self.centers[i], p.shape), vec))
            first = self.scene.cast_rays(rays.astype(np.float32))['primitive_ids'].numpy()
            visible = (first == ids[sample]) & (score > 0)
            if visible.any():
                winners.append((float(score[visible].sum()), i, float(visible.mean())))
        return sorted(winners, reverse=True)[:self.opts['ranked_cameras']]

    def first_mask(self, ids, cam):
        c, r, mat, d, size = cam
        reduction = self.opts['image_reduction']
        w, h = ((size+reduction-1)//reduction).astype(int)
        uv, ok = image_points(self.v[np.unique(self.f[ids])], cam, self.opts)
        if ok.all():
            pad = self.opts['mask_margin_px']
            x0,y0 = np.maximum(0,np.floor(uv.min(0)/reduction).astype(int)-pad)
            x1,y1 = np.minimum([w,h],np.ceil(uv.max(0)/reduction).astype(int)+pad)
        else:
            x0,y0,x1,y1 = 0,0,w,h
        yy,xx = np.mgrid[y0:y1,x0:x1]
        pix = (np.column_stack((xx.ravel(), yy.ravel()))+.5)*reduction
        xy = cv2.undistortPoints(pix[:,None,:], mat, d)[:,0]
        directions = np.column_stack((xy, np.ones(len(xy)))) @ r
        rays = np.column_stack((np.broadcast_to(c, directions.shape), directions))
        first = self.scene.cast_rays(rays.astype(np.float32))['primitive_ids'].numpy()
        mask = np.zeros((h,w), np.uint8)
        lookup = np.zeros(len(self.f)+1, bool)
        lookup[ids] = True
        mask[y0:y1,x0:x1] = (lookup[np.minimum(first,len(self.f))]*255).reshape(yy.shape)
        return mask

    def package(self, ids, directory):
        opts = self.opts
        for score, i, frac in self.rank(ids):
            gi, path, cam = self.cams[i]
            mask = self.first_mask(ids, cam)
            count = int(np.count_nonzero(mask))
            if count < opts['min_mask_px']:
                continue
            flags = {1:cv2.IMREAD_COLOR, 2:cv2.IMREAD_REDUCED_COLOR_2,
                     4:cv2.IMREAD_REDUCED_COLOR_4, 8:cv2.IMREAD_REDUCED_COLOR_8}
            image = cv2.imread(str(self.root/path), flags[opts['image_reduction']] |
                               cv2.IMREAD_IGNORE_ORIENTATION)
            if image is None or mask.shape != image.shape[:2]:
                raise ValueError(f'image unavailable or dimension mismatch: {path}')
            contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image, contours, -1, (30,60,245), 2, lineType=cv2.LINE_AA)
            for name, arr in [('best_view.jpg',image), ('mask.png',mask)]:
                if not cv2.imwrite(str(Path(directory)/name), arr):
                    raise OSError(directory)
            return dict(best_view=str(path), best_view_gi=gi, mask_px=count,
                        mask_type='visible_mesh', sampled_visible_fraction=round(frac,4))
        return dict(best_view=None, mask_px=0, mask_type='no_supported_view')
