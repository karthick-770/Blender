"""Turn the coloured print file into a 3MF that keeps its colours.

Usage: python otter_3mf.py otter_print_colour.ply otter_print.3mf   (PLY in millimetres, as otter_print.py writes it)
"""
import sys
import zipfile

import bpy
import numpy as np

SRC, DST = sys.argv[1:3]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.ply_import(filepath=SRC)
me = bpy.context.object.data
v = np.empty(len(me.vertices) * 3, np.float32)
me.vertices.foreach_get("co", v)
v = v.reshape(-1, 3)
f = np.empty(len(me.polygons) * 3, np.int32)
me.polygons.foreach_get("vertices", f)
f = f.reshape(-1, 3)
c = np.empty(len(v) * 4, np.float32)
me.color_attributes[0].data.foreach_get("color_srgb", c)
c = c.reshape(-1, 4)[:, :3]
c = np.clip(np.round(c * 255 / 4) * 4, 0, 255).astype(int)                 # steps too small to see, far smaller file
pal, k = np.unique(c, axis=0, return_inverse=True)
k = k.reshape(-1)
v = v - [v[:, 0].min(), v[:, 1].min(), v[:, 2].min()]                       # 3MF wants the model at positive coordinates

xml = ['<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" '
       'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
       'xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02" requiredextensions="m">\n'
       '<metadata name="Title">Otter with heart pebble</metadata>\n<resources>\n<m:colorgroup id="1">\n']
xml += ['<m:color color="#%02X%02X%02X"/>\n' % tuple(p) for p in pal]
a = f[:, 0]
xml.append('</m:colorgroup>\n<object id="2" type="model" name="Otter" pid="1" pindex="0">\n<mesh>\n<vertices>\n')
xml += ['<vertex x="%.4f" y="%.4f" z="%.4f"/>\n' % tuple(p) for p in v.tolist()]
xml.append('</vertices>\n<triangles>\n')
xml += ['<triangle v1="%d" v2="%d" v3="%d" pid="1" p1="%d" p2="%d" p3="%d"/>\n' % tuple(t) for t in np.c_[f, k[f]].tolist()]
xml.append('</triangles>\n</mesh>\n</object>\n</resources>\n<build>\n<item objectid="2"/>\n</build>\n</model>\n')

with zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
               '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
               '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
    z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
               '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    z.writestr("3D/3dmodel.model", "".join(xml))
print(f"3MF written: {len(v)} points, {len(f)} triangles, {len(pal)} colours")
