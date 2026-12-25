#!/usr/bin/env python3
"""Makes one HTML page out of the runs of build/gan: curves, images and times of all number types side by side.

    python3 tools/gan_report.py <name> [--channels 256] [--seed 42] [--folder results] [-o page.html]

Needs nothing but Python. The page contains everything and can be sent to somebody."""
import argparse, base64, csv, html, json, os, pathlib, struct, zlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
COLORS = {'float32': 1, 'bfloat16': 2, 'posit16_2': 3, 'posit16_1': 4, 'posit8_2': 5, 'posit8_3': 6, 'float16': 7}   # a type keeps its colour in every page
LIGHT = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
DARK = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263']
MEASURES = [('distance', 'Distance to real images', 'Fréchet distance, smaller is better'), ('kinds', 'Variety of the digits', '10 = all digits equally often'),
            ('loss_d', 'Loss of the discriminator', 'mean'), ('loss_g', 'Loss of the generator', 'mean'),
            ('d_real', 'D(x)', 'discriminator for real images'), ('d_fake', 'D(G(z))', 'discriminator for generated images')]

def title(t):
    return f"posit&lt;{t[5:].replace('_', ',')}&gt;" if t.startswith('posit') else t

def png(file):
    """build/gan writes its images without compression; here every image is compressed"""
    data = file.read_bytes()
    out, i = data[:8], 8
    while i < len(data):
        size, = struct.unpack('>I', data[i:i + 4])
        kind, body = data[i + 4:i + 8], data[i + 8:i + 8 + size]
        if kind == b'IDAT': body = zlib.compress(zlib.decompress(body), 9)
        out += struct.pack('>I', len(body)) + kind + body + struct.pack('>I', zlib.crc32(kind + body))
        i += 12 + size
    return 'data:image/png;base64,' + base64.b64encode(out).decode()

def duration(s):
    return f'{s / 3600:.1f} h' if s >= 5400 else f'{s / 60:.1f} min' if s >= 90 else f'{s:.0f} s'

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('name'); p.add_argument('--channels', default='256'); p.add_argument('--seed', default='42'); p.add_argument('--folder', default=ROOT / 'results', type=pathlib.Path); p.add_argument('-o', '--output')
    a = p.parse_args()
    runs = {}
    with open(a.folder / 'gan.csv') as f:
        for r in csv.DictReader(f):
            if (r['name'], r['channels'], r['seed']) == (a.name, a.channels, a.seed): runs.setdefault(r['type'], {})[int(r['epoch'])] = r      # a repeated epoch replaces the old one
    if not runs: raise SystemExit('there are no such runs in gan.csv')
    types = sorted(runs, key=lambda t: (t.startswith('posit'), COLORS.get(t, 9)))
    last = max(max(e) for e in runs.values())
    values = {t: {m: [float(runs[t][e][m]) if e in runs[t] else None for e in range(1, last + 1)] for m, _, _ in MEASURES} for t in types}
    images = {}
    for t in types:
        folder = a.folder / f'gan_{a.name}_{a.channels}_{t}_{a.seed}'
        images[t] = [png(folder / f'epoch_{e:03}.png') if (folder / f'epoch_{e:03}.png').exists() else None for e in range(1, last + 1)]
    any_run = next(iter(runs[types[0]].values()))
    rows = ''
    for t in types:
        e = runs[t]
        seconds, batches = sum(float(r['seconds']) for r in e.values()), sum(int(r['batches']) for r in e.values())
        end = e[max(e)]
        best = min(float(r['distance']) for r in e.values())
        rows += f"<tr><th scope=row><i style='background:var(--s{COLORS.get(t, 8)})'></i>{title(t)}</th><td>{len(e)}</td><td>{1000 * seconds / batches:.1f}</td><td>{duration(seconds / len(e))}</td><td>{duration(seconds)}</td>" + \
                ''.join(f"<td>{float(end[m]):.3f}</td>" for m in ('loss_d', 'loss_g', 'd_real', 'd_fake')) + f"<td>{float(end['distance']):.1f}</td><td>{best:.1f}</td><td>{float(end['kinds']):.2f}</td><td>{html.escape(', '.join(dict.fromkeys(r['where'] for r in e.values())))}</td></tr>"
    legend = ''.join(f"<span><i style='background:var(--s{COLORS.get(t, 8)})'></i>{title(t)}</span>" for t in types)
    data = json.dumps({'types': types, 'titles': {t: html.unescape(title(t)) for t in types}, 'slots': {t: COLORS.get(t, 8) for t in types}, 'values': values, 'images': images, 'measures': MEASURES, 'last': last})
    colors = lambda c: ''.join(f'--s{i + 1}:{x};' for i, x in enumerate(c))
    page = TEMPLATE.replace('@LIGHT@', colors(LIGHT)).replace('@DARK@', colors(DARK)).replace('@ROWS@', rows).replace('@LEGEND@', legend).replace('@LAST@', str(last)).replace('@DATA@', data) \
        .replace('@ABOUT@', f"{any_run['dataset']}, generator with {a.channels}/{int(a.channels) // 2} channels, batches of {any_run['batch']}, Adam with learning rate {any_run['rate']} and beta1 {any_run['beta1']}, seed {a.seed}. All types begin with the same weights and see the same images and the same noise in the same order.")
    out = pathlib.Path(a.output) if a.output else a.folder / f'gan_{a.name}_{a.channels}_{a.seed}.html'
    new = out.with_name(out.name + '.new')
    new.write_text(page, encoding='utf-8')
    os.replace(new, out)
    print(out)

TEMPLATE = '''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GAN in posits and floats</title>
<style>
:root{color-scheme:light dark;--bg:#fff;--ink:#1a1a1a;--soft:#666;--line:#e4e4e4;@LIGHT@}
@media(prefers-color-scheme:dark){:root{--bg:#191919;--ink:#efefef;--soft:#9c9c9c;--line:#333;@DARK@}}
body{margin:0 auto;padding:24px 16px 48px;max-width:1120px;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:32px 0 8px}h3{font-size:14px;margin:0}p{margin:0 0 12px;color:var(--soft);max-width:75ch}
i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px}
.legend{display:flex;flex-wrap:wrap;gap:4px 18px;margin:0 0 12px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:24px}.charts small{color:var(--soft)}
svg{display:block;width:100%;height:auto;overflow:visible}svg text{fill:var(--soft);font-size:11px}
.images{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px}.images img{width:100%;image-rendering:pixelated;border-radius:4px;display:block;margin-top:4px}
.scroll{overflow-x:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}th,td{padding:6px 12px;text-align:right;border-bottom:1px solid var(--line)}th:first-child,th:last-child,td:last-child{text-align:left}thead th{color:var(--soft);font-weight:500}tbody th{font-weight:500}
input{width:min(420px,100%);vertical-align:middle}
#tip{position:fixed;pointer-events:none;background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:6px 10px;font-size:13px;box-shadow:0 2px 8px #0003;display:none;z-index:2}
</style></head><body>
<h1>GAN in posits and floats</h1><p>@ABOUT@</p>
<h2>Time and last epoch</h2><div class="scroll"><table><thead><tr><th>Type</th><th>Epochs</th><th>ms per batch</th><th>per epoch</th><th>total</th><th>Loss D</th><th>Loss G</th><th>D(x)</th><th>D(G(z))</th><th>Distance</th><th>best</th><th>Variety</th><th>Computed by</th></tr></thead><tbody>@ROWS@</tbody></table></div>
<h2>Images, always from the same noise</h2><p><label>Epoch <b id="shown">@LAST@</b> <input id="epoch" type="range" min="1" max="@LAST@" value="@LAST@"></label></p><div class="images" id="images"></div>
<h2>Over the epochs</h2><div class="legend">@LEGEND@</div><div class="charts" id="charts"></div><div id="tip"></div>
<script>
const D=@DATA@,$=s=>document.querySelector(s),W=340,H=190,L=44,R=10,T=10,B=24,tip=$('#tip')
const show=e=>{$('#shown').textContent=e;for(const t of D.types){const i=$('#i_'+t),u=D.images[t][e-1];i.style.visibility=u?'':'hidden';if(u)i.src=u}}
for(const t of D.types){const f=document.createElement('div'),h=document.createElement('h3'),c=document.createElement('i'),i=document.createElement('img');c.style.background='var(--s'+D.slots[t]+')';h.append(c,D.titles[t]);i.id='i_'+t;i.alt='64 images of '+D.titles[t];f.append(h,i);$('#images').append(f)}
$('#epoch').oninput=e=>show(+e.target.value);show(D.last)
const nice=m=>{const p=10**Math.floor(Math.log10(m));return [1,2,2.5,5,10].map(f=>f*p).find(s=>s>=m)}
for(const [m,name,about] of D.measures){
 const all=D.types.flatMap(t=>D.values[t][m]).filter(v=>v!=null),step=nice(Math.max(...all,1e-9)/4),top=Math.ceil(Math.max(...all,1e-9)/step)*step
 const x=e=>L+(D.last>1?(e-1)/(D.last-1):.5)*(W-L-R),y=v=>H-B-v/top*(H-T-B)
 let s='';for(let v=0;v<=top+step/2;v+=step)s+=`<line x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)"/><text x="${L-6}" y="${y(v)+4}" text-anchor="end">${+v.toPrecision(3)}</text>`
 const every=Math.ceil(D.last/6);for(let e=1;e<=D.last;e++)if(e==1||e%every==0)s+=`<text x="${x(e)}" y="${H-6}" text-anchor="middle">${e}</text>`
 for(const t of D.types){const p=D.values[t][m].map((v,i)=>v==null?null:[x(i+1),y(v)]).filter(Boolean);s+=p.length>1?`<polyline points="${p.join(' ')}" fill="none" stroke="var(--s${D.slots[t]})" stroke-width="2" stroke-linejoin="round"/>`:`<circle cx="${p[0][0]}" cy="${p[0][1]}" r="4" fill="var(--s${D.slots[t]})"/>`}
 const f=document.createElement('div');f.innerHTML=`<h3>${name}</h3><small>${about}, per epoch</small><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${name}">${s}<line class="c" y1="${T}" y2="${H-B}" stroke="var(--soft)" visibility="hidden"/><rect x="${L}" y="0" width="${W-L}" height="${H}" fill="transparent"/></svg>`
 const g=f.querySelector('svg'),c=f.querySelector('.c')
 g.onpointermove=q=>{const b=g.getBoundingClientRect(),e=Math.min(D.last,Math.max(1,Math.round(1+((q.clientX-b.left)/b.width*W-L)/(W-L-R)*(D.last-1))));c.setAttribute('x1',x(e));c.setAttribute('x2',x(e));c.setAttribute('visibility','visible')
  tip.replaceChildren('Epoch '+e);for(const t of D.types){const v=D.values[t][m][e-1];if(v==null)continue;const r=document.createElement('div'),k=document.createElement('i');k.style.background='var(--s'+D.slots[t]+')';r.append(k,D.titles[t]+'  '+(+v.toPrecision(4)));tip.append(r)}
  tip.style.display='block';tip.style.left=Math.min(q.clientX+14,innerWidth-tip.offsetWidth-8)+'px';tip.style.top=Math.min(q.clientY+14,innerHeight-tip.offsetHeight-8)+'px'}
 g.onpointerleave=()=>{tip.style.display='none';c.setAttribute('visibility','hidden')}
 $('#charts').append(f)}
</script></body></html>'''
main()
