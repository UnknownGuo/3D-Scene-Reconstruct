"""Release COLMAP caches once the last input has been processed, before PLY export."""
import build_fusion as base
from coreio import X, require, load, save, sha
import sys
original = base.source


def compact_source():
    s = original()
    start = s.index('  fused_points_.reserve(total_fused_points);')
    end = s.index('  if (fused_points_.empty()) {',start)
    instead = '''
  // Cached mode is single threaded. Transfer each complete array in order.
  if (num_threads != 1 || task_fused_points_.size() != 1 ||
      task_fused_points_visibility_.size() != 1 ||
      task_fused_points_[0].size() != total_fused_points ||
      task_fused_points_visibility_[0].size() != total_fused_points)
    throw std::runtime_error("Unexpected fusion output ordering");
  workspace_.reset();
  fused_pixel_masks_.clear();
  fused_points_.swap(task_fused_points_[0]);
  fused_points_visibility_.swap(task_fused_points_visibility_[0]);

'''
    return s[:start]+instead+s[end:]


if __name__=='__main__':
    label=sys.argv[1]
    base.source=compact_source
    base.build(label)
    file=X/'native'/('fusion-'+label)/'verified.json'
    report=load(file)
    report['inputs'][__file__]=sha(__file__)
    save(file,report)
