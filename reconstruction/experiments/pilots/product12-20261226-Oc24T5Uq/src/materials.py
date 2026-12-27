"""Adjustable reference values for package testing. No local radio fitting is implied."""
from exchange import MAT,EV
import math
# epsilon_r, sigma_S_per_m, effective_slab_m, scattering amplitude, Blender sRGB, label
SPEC={
'concrete':(5.3,.085,.24,.14,'c9c2b2','建筑混凝土'),
'brick':(3.9,.03,.22,.17,'ba8a6c','砖混外墙'),
'roof_metal':(1.,1e6,.0012,.07,'839eab','金属屋盖'),
'tile':(4.2,.026,.035,.15,'b96d4f','瓦屋顶'),
'asphalt':(4.2,.04,.14,.11,'949794','沥青与硬地'),
'plastic':(2.7,.021,.015,.16,'bb6958','塑胶运动场'),
'water':(75.,1.3,1.,.015,'477d9b','淡水面'),
'metal':(1.,1e6,.0015,.1,'708591','金属车身'),
'rubber':(3.2,.047,.034,.26,'35393c','橡胶轮与履带'),
'soil_dry':(4.,.018,.35,.19,'bbaa83','干土'),
'soil_wet':(18.,.19,.35,.17,'877960','湿土'),
'grass':(7.,.054,.18,.28,'9ab37c','草地与表土'),
'crop':(11.,.11,.35,.32,'a9ad6a','农田与表土'),
'canopy':(1.55,.009,1.,.45,'4a846b','乔木树冠'),
'wood':(2.,.019,.18,.16,'795843','树干与木材'),
'shrub':(2.25,.02,.56,.42,'739552','灌木'),
'stone':(5.7,.035,.32,.11,'ab9b85','石材')}
EVIDENCE=dict(zip(EV,('148a9d','6487d7','e79d35','8e8791')))
def palette():
    req=set(SPEC)==set(MAT)
    if not req:raise ValueError('Incomplete material library')
    f=3.5e9;materials={}
    for name,(er,sig,d,scatter,color,label)in SPEC.items():
        props=dict(relative_permittivity=er,conductivity=sig,thickness=d,scattering_coefficient=scatter,xpd_coefficient=0.)
        m=dict(label_zh=label,srgb=color,model='radio-material',parameters=props,frequency_overrides={},measurement='engineering_proxy')
        if name in ('canopy','shrub'):
            # Bulk dielectric field decay only. Excludes interface and secondary scattering losses.
            omega=2*math.pi*f
            alpha=omega/299792458.*math.sqrt(er*.5*(math.hypot(1.,sig/(omega*8.8541878128e-12*er))-1.))
            m.update(reference_normal_bulk_loss_db_per_slab=20*math.log10(math.e)*alpha*d,
                     loss_note='Normal-incidence bulk term at reference frequency, per equivalent slab. RT uses thickness, permittivity, conductivity and scattering. No separate dB multiplier.')
        materials[name]=m
    return dict(reference_frequency_hz=f,units=dict(conductivity='S/m',thickness='m',frequency='Hz'),
        note='Uncalibrated, adjustable effective slab assumptions. No measured electromagnetic accuracy. Override values for a frequency with a decimal integer Hz key under frequency_overrides and use scene_tools.load().',
        evidence_srgb=EVIDENCE,materials=materials)
