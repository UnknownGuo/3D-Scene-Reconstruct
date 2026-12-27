"""Split the combined depth pass into exact, non-overlapping role receipts."""
def split(framebook,receipts):
    primary={f['name'] for f in framebook if f['role']=='primary'}
    review={f['name'] for f in framebook if f['role']=='review'}
    if primary&review or set(receipts)!=primary|review:
        raise ValueError('depth receipt outside registered camera roles')
    if any(set(receipts[k])!={'depth'} for k in primary):
        raise ValueError('unexpected primary modality in depth comparison')
    if any('depth' not in receipts[k] for k in review):
        raise ValueError('untraced review projection')
    return ({k:receipts[k] for k in sorted(primary)}, {k:receipts[k] for k in sorted(review)})
