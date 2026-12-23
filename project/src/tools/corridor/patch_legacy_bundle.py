"""Expose the pinned game dependencies for the independent corridor streamer."""
from pathlib import Path
import sys


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Could not identify the unique game anchor: {old[:90]}')
    return text.replace(old, new, 1)


build = Path(sys.argv[1])
output = Path(sys.argv[2])
output.mkdir(parents=True, exist_ok=True)
bundle = (build / 'build/sketchbook.min.js').read_text()
bundle = replace_once(bundle, 'n.p="",n(n.s=35)}([', 'n.p="",(function(api){api.CorridorDependencies={THREE:n(0),CANNON:n(1),GLTFLoader:n(12).GLTFLoader,Bus:n(21).Bus,KERB_GROUP:n(21).KERB_GROUP};return api})(n(n.s=35))}([')
bundle = replace_once(bundle, 'a.teleport(this.meta.spawn.pos[0],this.meta.groundY+1,this.meta.spawn.pos[1],this.meta.spawn.yaw),this.stopIndex=0', 'this.corridor?this.corridor.returnToStart(a):(a.teleport(this.meta.spawn.pos[0],this.meta.groundY+1,this.meta.spawn.pos[1],this.meta.spawn.yaw),this.stopIndex=0)')
bundle = replace_once(bundle, "html:'<p style=\"text-align:left\">You drive a red bi-articulated TransMilenio bus on the Av. NQS busway past the <b>Universidad Nacional</b> station in Bogotá.</p><p style=\"text-align:left\">Stop with", "html:(this.corridorMode?'<p style=\"text-align:left\">Start near <b>Avenida El Dorado</b> and explore the expanded map between Mazurén and San Mateo. Follow the marked platforms to board passengers.</p>':'<p style=\"text-align:left\">Drive the Av. NQS busway past the <b>Universidad Nacional</b> station in Bogotá.</p>')+'<p style=\"text-align:left\">Stop with")
(output / 'sketchbook.min.js').write_text(bundle)
index = (build / 'index.html').read_text()
index = replace_once(index, 'content="Drive a bi-articulated TransMilenio bus along Bogotá’s Avenida NQS and line up at the platforms to board passengers."', 'content="Start near Avenida El Dorado and drive a bi-articulated TransMilenio bus across Bogotá to Mazurén or San Mateo."')
index = replace_once(index, 'build/sketchbook.min.js?v=lane-kerbs-9', 'build/sketchbook.min.js?v=corridor-2')
index = replace_once(index, "\t<script>\n\t\tconst game = new Sketchbook.TransmilenioGame('build/assets/');\n\t</script>", "\t<script src=\"build/corridor-runtime.js?v=2\"></script>\n\t<script>\n\t\tBogotaCorridor.start(Sketchbook, 'build/assets/');\n\t</script>")
(output / 'index.html').write_text(index)
