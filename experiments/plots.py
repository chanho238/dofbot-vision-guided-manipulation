"""Small deterministic SVG charts. Counts and scales come from the included records."""
from collections import defaultdict
from html import escape

INK, SUB, TEAL, BLUE, AMBER, LINE = '#122e43','#496279','#00786c','#2762a4','#bf531a','#dbe5ec'


class SVG:
    def __init__(self, title, height):
        self.body=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" width="1000" height="{height}" role="img">',
                   f'<title>{escape(title)}</title>', '<rect width="100%" height="100%" fill="#f7fafb"/>',
                   '<g font-family="Arial, sans-serif">']
        self.text(36,46,title,26,INK,700)

    def text(self,x,y,s,size=16,color=SUB,bold=400,anchor='start'):
        self.body.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{bold}">{escape(str(s))}</text>')

    def rect(self,x,y,w,h,c):
        self.body.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h}" fill="{c}"/>')

    def end(self):
        return '\n'.join(self.body+['</g></svg>',''])


def overview(d):
    c=SVG('What remains after visual verification?',436)
    t=d['total']
    n=t['n']
    c.text(36,76,f'Development trials   /   {n} autonomous sorting attempts   /   system labels')
    x=36
    for label,k,col in [('Accepted',t['success'],TEAL),('Reclassified',t['rejected'],AMBER),
                        ('No verdict',t['missing'],'#c7d2df'),('Motion failure',n-t['motion'],INK)]:
        w=928*k/n
        c.rect(x,100,w,38,col)
        if w>160:
            c.text(x+14,126,f'{label}   {k}',18,'white',700)
        x+=w
    c.text(36,164,f"Motion completed: {t['motion']}/{n} ({100*t['motion']/n:.1f}%)",17,INK,700)
    c.text(964,164,f"No verdict: {t['missing']}    /    Motion failure: {n-t['motion']}",16,SUB,400,'end')
    c.text(36,215,'System acceptance by logged object',20,INK,700)
    c.text(616,215,'Workspace   /   accepted per attempt',18,INK,700)
    labels={'carton':'Carton','yakult':'Drink bottle','vinyl_bag':'Vinyl bag','snack_wrapper':'Snack wrapper',
            'paper_ball':'Paper ball','yogurt_cup':'Yogurt cup','black_bag':'Black bag'}
    for i,(k,g) in enumerate(sorted(d['object'].items(),key=lambda p:-p[1]['pct'])):
        y=239+24*i
        c.text(36,y+11,labels[k],15)
        c.rect(163,y,260,10,LINE)
        c.rect(163,y,2.6*g['pct'],10,TEAL)
        c.text(440,y+11,f"{g['success']}/{g['n']}   ({g['pct']:.1f}%)",15,INK)
    for i,title in enumerate(['Left','Center','Right']):
        c.text(718+i*98,253,title,15,SUB,400,'middle')
    for i in range(9):
        g=d['cell'][str(i)]
        x,y=671+i%3*98,265+(2-i//3)*42
        if i%3==0:
            c.text(656,y+23,['Near','Mid','Far'][i//3],15,SUB,400,'end')
        c.rect(x,y,94,37,'#d4e2ec' if g['n']<10 else ('#b7e3db' if g['pct']>=60 else '#f7dfc8'))
        c.text(x+47,y+24,f"{g['success']}/{g['n']}",17,INK,700,'middle')
    c.text(964,415,'Small samples in gray (n < 10)',14,SUB,400,'end')
    return c.end()


def commands(records):
    groups=defaultdict(list)
    for r in records:
        groups[r['episode']].append(r)
    c=SVG('How much of the demonstration actually varied?',352)
    colors={'left':BLUE,'center':TEAL,'right':AMBER}
    c.text(36,77,f'{len(groups)} carton demonstrations   /   commanded angles, not encoder readings')
    for i,(name,color) in enumerate(colors.items()):
        c.rect(688+i*96,65,16,10,color)
        c.text(710+i*96,76,name)
    for j,(key,label,lo,hi) in enumerate([('cmd2','J2 shoulder change (deg)',-40,10),('cmd6','J6 gripper command (deg)',0,180)]):
        x=85+j*478
        c.text(x,120,label,18,INK,700)
        for val in (hi,(hi+lo)/2,lo):
            y=139+144*(hi-val)/(hi-lo)
            c.rect(x,y,393,1,LINE)
            c.text(x-10,y+5,f'{val:g}',14,SUB,400,'end')
        for seq in groups.values():
            t0=float(seq[0]['seconds'])
            duration=float(seq[-1]['seconds'])-t0
            base=float(seq[0][key]) if not j else 0
            pts=[]
            for row in seq:
                u=x+393*(float(row['seconds'])-t0)/duration
                v=139+144*(hi-float(row[key])+base)/(hi-lo)
                pts.append(f'{u:.1f},{v:.1f}')
            c.body.append('<polyline points="'+' '.join(pts)+'" fill="none" stroke="'+colors[seq[0]['position']]+'" stroke-width="1.8" opacity="0.68"/>')
        c.text(x,306,'0%',14)
        c.text(x+393,306,'100%',14,SUB,400,'end')
    c.text(500,334,'Time normalized within each demonstration',16,SUB,400,'middle')
    return c.end()


def comparisons(source):
    """Plot separately reported experiments, with a common zero origin."""
    d = {(r['experiment'],r['condition']):float(r['mae_deg']) for r in source}
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="300" viewBox="0 0 1050 300">',
             '<title>Reported input ablation and demonstration count experiments</title>',
             '<rect width="1050" height="300" fill="#f6f9fc" rx="14"/>',
             '<g font-family="Arial, Helvetica, sans-serif" fill="#153348">']
    for x, group, label, series in [
        (26,'input','Which inputs matter?', [('joints_only','Joints only'), ('rgb_joints','RGB + joints'), ('rgb_masked_at_eval','RGB masked¹')]),
        (547,'demo_count','How many demonstrations?', [('2','2 demos'),('6','6 demos'),('10','10 demos')])]:
        parts.append(f'<text x="{x}" y="40" font-size="22" font-weight="bold">{label}</text>')
        parts.append(f'<text x="{x}" y="70" font-size="16">MAE in degrees · lower is better</text>')
        for i,(key,desc) in enumerate(series):
            v=d[group,key]
            y=110+43*i
            color='#007568' if (group,key) in {('input','joints_only'),('demo_count','10')} else '#456988'
            parts.append(f'<text x="{x}" y="{y+6}" font-size="17">{desc}</text>')
            parts.append(f'<rect x="{x+135}" y="{y-10}" width="{v*91:.1f}" height="20" rx="3" fill="{color}"/>')
            parts.append(f'<text x="{x+145+v*91:.1f}" y="{y+6}" font-size="17" font-weight="bold">{v:.2f}°</text>')
    parts.append('<path d="M519 30V216 M26 232H1024" stroke="#c9d6df"/>')
    parts.append('<text x="26" y="267" font-size="16">¹ Masked at evaluation only. Panels show separate experiments transcribed from the project report.</text></g></svg>')
    return ''.join(parts)+'\n'
