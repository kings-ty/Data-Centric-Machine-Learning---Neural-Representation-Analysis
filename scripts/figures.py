"""Render six portable, self-contained SVG research figures from released tables."""
import base64
import csv
import json
import statistics
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
NAVY, BLUE, TEAL, ORANGE, PURPLE = '#173454','#2566ad','#087e78','#b6511b','#7351a2'
INK, LIGHT, GRID = '#213448','#f2f6f8','#d5dfe6'
COL = {'A':NAVY,'B':BLUE,'D':PURPLE,'E1':TEAL,'E1-M':ORANGE}


def rows(name):
    with (ROOT/'results'/f'{name}.csv').open() as f:
        return list(csv.DictReader(f))


class Figure:
    def __init__(self, title, subtitle, height):
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 960 {height}" role="img"><title>{escape(title)}</title><desc>{escape(subtitle)}</desc><rect width="960" height="{height}" fill="white"/>']
        self.text(32,44,title,30,bold=True)
        self.text(33,74,subtitle,16)
        self.line(32,92,928,92,GRID)

    def text(self,x,y,s,size=16,color=INK,bold=False,anchor='start'):
        self.parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="DejaVu Sans,Arial,sans-serif" font-weight="{700 if bold else 400}" text-anchor="{anchor}" font-size="{size}">{escape(str(s))}</text>')

    def rect(self,x,y,w,h,color):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def line(self,x1,y1,x2,y2,color,width=1):
        self.parts.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>')

    def dot(self,x,y,r,color,square=False):
        if square:
            self.rect(x-r,y-r,2*r,2*r,color)
        else:
            self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

    def photo(self,x,y,w):
        data = base64.b64encode((ROOT/'figures/corn.jpg').read_bytes()).decode()
        self.parts.append(f'<image x="{x}" y="{y}" width="{w}" height="{w}" xlink:href="data:image/jpeg;base64,{data}"/>')

    def save(self,name):
        (ROOT/'figures'/f'{name}.svg').write_text('\n'.join(self.parts+['</svg>']))


def overview():
    f=Figure('From verified labels to hidden representations','Research design  /  Open Images V7 · 18-class multi-label classification',440)
    f.photo(32,116,152)
    f.text(32,293,'Validation example',15,bold=True)
    f.text(32,314,'Corn · Fruit negative',14)
    f.text(215,134,'150,000',38,NAVY,True)
    f.text(215,159,'verified training images',17)
    f.text(215,200,'01   Verify labels',20,NAVY,True)
    f.text(215,225,'Positive  /  negative  /  unknown',15)
    f.text(215,254,'02   Select unique images',20,TEAL,True)
    f.text(215,278,'Random prefix or label-aware coverage',15)
    f.text(610,134,'1k – 50k',38,BLUE,True)
    f.text(610,159,'images per training cohort',17)
    f.text(610,200,'03   Train ResNet-18',20,BLUE,True)
    f.text(610,225,'Probe · last stage · full fine-tuning',15)
    f.text(610,254,'04   Evaluate & extract',20,PURPLE,True)
    f.text(610,278,'41,620 validation images · five layers',15)
    f.rect(32,335,896,72,NAVY)
    f.text(52,365,'Can a better-selected cohort recover validation accuracy with fewer images?',21,'white',True)
    f.text(52,390,'Outputs   •   masked mAP and AP   •   learning curves   •   feature distances and attribution',16,'white')
    f.text(33,430,'Photo: Rosana Prada · CC BY 2.0 · cropped',13)
    f.save('01-overview')


def selection():
    f=Figure('Supervision at a fixed 10,000 images','Observed class–image labels  /  Each image has 18 possible binary labels.',455)
    cover=rows('coverage')
    for i,(name,prefix,color) in enumerate([('Random','B_original',BLUE),('Label-aware','E1_balanced',TEAL)]):
        y=142+69*i
        p,n,u=[sum(int(r[prefix+'_'+k]) for r in cover) for k in ['positive','negative','unknown']]
        f.text(32,y,name,19,color,True)
        f.text(160,y,f'{p:,} positive   +   {n:,} negative   =   {p+n:,} verified',17)
        x=160
        for val,c in [(p,TEAL),(n,ORANGE),(u,GRID)]:
            w=760*val/(p+n+u);f.rect(x,y+10,w,13,c);x+=w
        f.text(910,y,f'{u:,} unknown',15,INK,anchor='end')
    f.text(32,278,'Images by number of observed labels',19,NAVY,True)
    for i,(name,rr,key,color) in enumerate([('Random',rows('baseline_density'),'observed_labels',BLUE),('Label-aware',rows('density'),'observed_labels_per_image',TEAL)]):
        rr=[r for r in rr if r.get('subset',r.get('condition'))==('B' if i==0 else 'E1')]
        for j,(lo,hi) in enumerate([(0,0),(1,1),(2,2),(3,3),(4,4),(5,18)]):
            n=sum(int(r['images']) for r in rr if lo<=int(r[key])<=hi)
            x=55+150*j+i*43
            h=n/55
            f.rect(x,385-h,32,h,color);f.text(x+16,378-h,str(n),13,color,anchor='middle')
            if i==0:f.text(x+35,407,str(lo) if lo<5 else '5+',15,anchor='middle')
    f.text(32,439,'Selection uses verified SQL rows, weighted quota deficits across 36 cells, then a stable fill.',16)
    f.save('02-selection')


def efficiency():
    f=Figure('How many images reach the same validation mAP?','Best official validation mAP (%)  /  Mean ± one SD. Training sizes are spaced categorically.',555)
    table=rows('efficiency'); sizes=[1000,5000,7500,10000,25000,50000]
    for panel,epochs in enumerate([3,10]):
        left=62+panel*470
        f.text(left,133,f'{epochs} epochs',23,NAVY,True)
        def y(v):return 405-(v-75)*23
        for v in [76,78,80,82,84,86]:
            f.line(left,y(v),left+374,y(v),GRID)
            f.text(left-8,y(v)+4,str(v),13,anchor='end')
        for i,n in enumerate(sizes):
            f.text(left+15+i*68,433,f'{n/1000:g}k',14,anchor='middle')
        for lab,color,square in [('random',BLUE,False),('label_aware',TEAL,True)]:
            pts=[]
            for r in sorted(table,key=lambda a:int(a['images'])):
                if int(r['epochs'])!=epochs or r['method']!=lab:continue
                x=left+15+sizes.index(int(r['images']))*68+(-3 if not square else 3)
                v=float(r['mean_map'])*100;s=float(r['sd'])*100
                pts.append((x,y(v)))
                f.line(x,y(v-s),x,y(v+s),color,2)
                for t in [v-s,v+s]:f.line(x-4,y(t),x+4,y(t),color,1.5)
            for a,b in zip(pts,pts[1:]):f.line(*a,*b,color,2)
            for x,yy in pts:f.dot(x,yy,4.5,color,square)
    f.text(32,466,'●  Random',17,BLUE,True);f.text(190,466,'■  Label-aware',17,TEAL,True)
    f.text(32,495,'1k, 5k, 10k and historical Random 50k: SD over 3 training seeds on one cohort.',15)
    f.text(32,518,'Frontier: SD over 3 selection-seed means, each averaged over 3 training seeds. Missing sizes have no point.',15)
    extension = {r['method']: float(r['mean_map'])*100 for r in table
                 if r['images']=='5000' and r['epochs']=='6'}
    f.text(32,541,f"Separate 5k extension (6 epochs): Random {extension['random']:.2f}% · Label-aware {extension['label_aware']:.2f}%.",15)
    f.save('03-efficiency')


def architecture():
    f=Figure('Where fine-tuning enters ResNet-18','Architecture schematic  /  Shapes for one 224 × 224 RGB crop; stage labels give channels × spatial side².',425)
    names=['Input','Stem','Layer 1','Layer 2','Layer 3','Layer 4','GAP','Head']
    shapes=['3 × 224²','64 × 56²','64 × 56²','128 × 28²','256 × 14²','512 × 7²','512-D','18 logits']
    for j,(name,shape) in enumerate(zip(names,shapes)):
        x=210+j*91
        f.text(x,130,name,15,NAVY,True,'middle');f.text(x,154,shape,13,anchor='middle')
    for i,(name,code,num) in enumerate([('Linear probe','A',9234),('Layer 4 + head','D',8402962),('Full fine-tuning','B',11185746)]):
        y=193+66*i;f.text(32,y+8,name,18,COL[code],True)
        f.text(32,y+29,f'{num:,} · {num/11185746:.1%}',14)
        for j in range(8):
            trainable=j==7 or (j==5 and code=='D') or (1<=j<=5 and code=='B')
            stat='—' if j in (0,6) else ('train' if trainable else 'fixed')
            x=170+j*91;f.rect(x,y-11,81,33,TEAL if trainable else LIGHT)
            f.text(x+40,y+11,stat,15,'white' if trainable else NAVY,anchor='middle')
    f.text(32,391,'Stem includes conv1 (64 × 112²), BatchNorm, ReLU and max pool. GAP averages each final channel.',16)
    f.save('04-finetuning')


def outcomes():
    f=Figure('One selection change, eighteen class outcomes','10k images · best validation mAP in epochs 1–3 · 3 paired training seeds',565)
    rr=rows('strategy_runs')
    for i,code in enumerate(['A','D','B','E1','E1-M']):
        vals=[100*float(r['masked_map']) for r in rr if r['model']==code]
        x=46+i*182;f.text(x,137,code,19,COL[code],True)
        f.text(x,176,f'{statistics.mean(vals):.2f}%',30,COL[code],True)
        f.text(x,201,dict(A='Probe',D='Last stage',B='Random',E1='Label-aware').get(code,'Masked E1'),16)
    f.text(32,252,'Class AP change   /   E1 minus B, percentage points',21,NAVY,True)
    rr=sorted(rows('class_ap_delta'),key=lambda r:-float(r['mean_delta_pp']))
    for i,r in enumerate(rr):
        x=32+i%6*151;y=271+i//6*78;v=float(r['mean_delta_pp'])
        c=TEAL if v>=0 else ORANGE
        f.rect(x,y,143,65,'#e0f2ef' if v>=0 else '#fbeae0')
        f.rect(x,y,3+min(138,abs(v)*14),5,c)
        f.text(x+8,y+28,r['class'],14);f.text(x+8,y+53,f'{v:+.2f}',20,c,True)
    f.text(32,540,'Signed values and strip lengths encode change. E1-M retains the E1 images and masks verified labels.',15)
    f.save('05-outcomes')


def representations():
    f=Figure('A feature shift can coexist with a small AP change','Seed 123 · same 41,620 validation images · spatially pooled features · CKA on 4,096 fixed IDs',705)
    sim=rows('layer_similarity')
    for panel,(field,title) in enumerate([('cosine_mean','Mean same-image cosine'),('linear_CKA','Linear CKA')]):
        x=32+panel*477;f.text(x,128,title,20,NAVY,True)
        for j,k in enumerate(['L1','L2','L3','L4/GAP']):f.text(x+78+89*j,155,k,15,anchor='middle')
        for i,m in enumerate(['A','B','D','E1']):
            yy=165+34*i;f.text(x,yy+23,m,17,COL[m],True)
            for j in range(4):
                v=float(next(r[field] for r in sim if r['model_a']=='pretrained' and r['model_b']==m and r['layer']==f'layer{j+1}'))
                c='#%02x%02x%02x'%tuple(int(a+(b-a)*min(1,max(0,(v-.6)/.4))) for a,b in zip((235,243,246),(60,115,143)))
                f.rect(x+38+j*89,yy,82,30,c);f.text(x+78+j*89,yy+21,f'{v:.3f}',15,'white' if v>.85 else INK,anchor='middle')
    f.text(32,347,'B → E1  /  18 classes',19,NAVY,True)
    f.text(502,347,'Tool  /  common PCA basis',19,NAVY,True)
    rr=[r for r in rows('ap_separation_changes') if (r['model_a'],r['model_b'],r['layer'])==('B','E1','avgpool')]
    xs=[float(r['delta_margin']) for r in rr];ys=[float(r['delta_ap_pp']) for r in rr]
    def sx(v):return 65+(v-min(xs))/(max(xs)-min(xs))*310
    def sy(v):return 551-(v+10)*8
    for y in [-5,0,5,10]:
        f.line(55,sy(y),383,sy(y),GRID);f.text(49,sy(y)+4,str(y),13,anchor='end')
    f.line(sx(0),369,sx(0),551,GRID)
    for r,x,y in zip(rr,xs,ys):
        f.dot(sx(x),sy(y),4,TEAL if y>0 else ORANGE)
        if r['class_name'] in ['Tool','Television']:f.text(sx(x)+5,sy(y)-5,r['class_name'],13)
    f.text(55,581,'Δ separation margin →',15)
    rho = next(float(r['spearman_rho']) for r in rows('ap_separation_correlations')
               if (r['model_a'],r['model_b'],r['layer'])==('B','E1','avgpool'))
    f.text(55,605,f'Vertical: Δ AP (pp)  ·  Spearman ρ = {rho:.3f}',14)
    pts=rows('tool_pca'); xx=[float(r['PC1']) for r in pts];yy=[float(r['PC2']) for r in pts]
    for j,m in enumerate(['B','E1']):
        x=485+221*j
        f.rect(x,374,210,180,LIGHT)
        for r in pts:
            if r['model']!=m:continue
            px=x+5+(float(r['PC1'])-min(xx))/(max(xx)-min(xx))*200
            py=549-(float(r['PC2'])-min(yy))/(max(yy)-min(yy))*170
            pos=r['verified']=='1';f.dot(px,py,1.9,ORANGE if pos else BLUE,pos)
        f.text(x+4,577,m,16,COL[m],True)
    f.text(486,605,'■ verified positive   ● verified negative',15)
    pc1,pc2 = json.loads((ROOT/'results/pca_variance.json').read_text())
    f.text(32,652,f'PCA: PC1 {pc1:.2%}, PC2 {pc2:.2%}, combined {pc1+pc2:.2%} of reference variance.',16)
    f.text(32,679,'The classifier ranks images in 512 dimensions. The projection and correlations are descriptive.',15)
    f.save('06-representation')


if __name__=='__main__':
    overview()
    selection()
    efficiency()
    architecture()
    outcomes()
    representations()
