#!/usr/bin/env python3
"""Offline image builder for the pinned checkpoint. No decoder, HDL or test runs.

Output is little-endian binary for host/DMA transfer. Physical addresses are not
assumed. A tensor's file offset is never a board's DDR address.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import struct
import sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from workflow.core import MODEL, CONFIGS, file, read, digest, BIND, check

def layout():
    """Order is exactly memory_map_weights() -> init_quantized_tensors()."""
    pos=256
    entries={}
    for name,depth in [('attention_norm',28),('ffn_norm',28),('final_norm',1)]:
        entries[name]={'offset':pos,'rows':depth,'columns':3072,'type':'float32-le'}
        pos+=depth*3072*4
    for name,layers,nrow,ncol in [('token',1,128256,3072),('Wq',28,3072,3072),
            ('Wk',28,1024,3072),('Wv',28,1024,3072),('Wo',28,3072,3072),
            ('W1',28,8192,3072),('W2',28,3072,8192),('W3',28,8192,3072)]:
        n=nrow*ncol
        entries[name]=dict(offset=pos,layers=layers,rows=nrow,columns=ncol,
            scale_offset=pos+n,layer_stride=n+n//64*4,group=64,
            type='int8 followed by a float32-le scale plane per layer')
        pos+=layers*entries[name]['layer_stride']
    return {'entries':entries,'checkpoint_bytes':pos,'classifier':'alias token, separate coefficient table',
            'offset_units':'bytes from file start, little-endian','header_bytes':256}

def read_range(path,start,n):
    with Path(path).open('rb') as inp:
        inp.seek(start)
        data=inp.read(n)
    check(len(data)==n,'incomplete image source '+str(path))
    return data

def write_bytes(folder,name,data,metadata):
    target=folder/name
    with target.open('xb') as out:out.write(data)
    return {**metadata,'file':name,'bytes':len(data),'sha256':digest(target)}

def words(folder,name,values,metadata,signed=False):
    return write_bytes(folder,name,struct.pack('<'+str(len(values))+('i' if signed else 'I'),*values),metadata)

def rms_table():
    with (ROOT/'decoder/params/shared/rms_integer.csv').open() as f:
        rows=[(int(t['index']),int(t['value'])) for t in csv.DictReader(f) if t['record_type']=='lut']
    rows.sort()
    check([i for i,_ in rows]==list(range(256)),'rsqrt LUT addressing')
    return [code for _,code in rows]

def get_layer(cfg,i):
    with (ROOT/'decoder/layers.csv').open() as f:
        return next(r for r in csv.DictReader(f) if r['configuration']==cfg and int(r['layer'])==i)

def table_paths(cfg):
    plan=read('decoder/configs/'+cfg+'.json')
    return {k:ROOT/v for k,v in {**plan['arguments'],**plan['environment']}.items() if v.startswith('decoder/params/')}

def get_coeffs(name,layer,row,n,raw,formats,paths):
    groups=n//64
    index=(layer*3072+row)*groups
    if name in ('Wq','Wk','Wv','W1','W3'):
        # combined_prepare: both source scales are stored as binary32; their
        # product is evaluated as double before rounding to the positive code.
        scale=formats['QKV_input_scale' if name in ('Wq','Wk','Wv') else 'W1_W3_input_scale']
        activation=struct.unpack('<f',struct.pack('<f',float(scale)))[0]
        values=[math.floor(math.ldexp(x*activation,32)+0.5) for x, in struct.iter_unpack('<f',raw)]
        check(all(0<=v<2**32 for v in values),'combined coefficient range')
        return values,32
    if name=='Wo':
        direct=formats['configuration'].startswith('direct24_')
        payload=read_range(paths['RUNQ_WO14_TABLE'],8+16*index,groups*16)
        return [pair[0 if direct else 1] for pair in struct.iter_unpack('<QQ',payload)],24 if direct else 32
    if name=='W2':
        # Mode 7 uses coefficient plane floor(7/3)=2 and output grid 7%3=1.
        pos=4+4*(2*28*3072*128+index)
        payload=read_range(paths['RUNQ_W20_COEFFICIENTS'],pos,4*groups)
        return list(struct.unpack('<128I',payload)),32
    if name=='classifier':
        pos=16+4*(128256*48+row*48)
        payload=read_range(paths['RUNQ_C26_TABLE'],pos,4*groups)
        return list(struct.unpack('<48I',payload)),24
    if name=='token':
        pos=16+8*row*48
        payload=read_range(paths['RUNQ_EMB16_COEFFICIENTS'],pos,8*groups)
        return list(struct.unpack('<48Q',payload)),40
    raise ValueError(name)

def row_image(folder,a,paths,formats):
    entry=layout()['entries']['token' if a.tensor=='classifier' else a.tensor]
    check(0<=a.row<entry['rows'],'row outside tensor')
    cols=entry['columns']
    layer=0 if entry['layers']==1 else a.layer
    delta=entry['layer_stride']*layer
    w_addr=entry['offset']+delta+cols*a.row
    s_addr=entry['scale_offset']+delta+4*(cols//64)*a.row
    model=file(MODEL)
    check(digest(model)==BIND['sha256'][MODEL],'use the pinned checkpoint')
    weights=read_range(model,w_addr,cols)
    scales=read_range(model,s_addr,4*(cols//64))
    coefficients,frac=get_coeffs(a.tensor,layer,a.row,cols,scales,formats,paths)
    word='Q' if a.tensor=='token' else 'I'
    packed=struct.pack('<'+str(len(coefficients))+word,*coefficients)
    metadata=dict(tensor=a.tensor,layer=layer,row=a.row,checkpoint_weight_byte=w_addr,
       checkpoint_scale_byte=s_addr,weight_type='int8, ascending lanes',group=64,
       coefficient_byte_in_image=cols,coefficient_fraction_bits=frac,
       coefficient_container_bits=64 if word=='Q' else 32,coefficient_count=len(coefficients))
    return write_bytes(folder,'row.bin',weights+packed,metadata)

def nonlinearity(folder,paths):
    files=[words(folder,'rsqrt.bin',rms_table(),dict(fraction=23,entry_bits=24,word_bits=32))]
    for k,fn,start,length,kind in [
        ('RUNQ_ROPE_LUT','rope.bin',0,8192*64*8,'int32 cos, sin; F30'),
        ('RUNQ_SOFTMAX_INTEGER_TABLE','exp.bin',8,50177*4,'uint32; F30'),
        ('RUNQ_SOFTMAX_INTEGER_TABLE','recip.bin',8+50177*4,1024*4,'uint32; soft_reciprocal')]:
        files.append(write_bytes(folder,fn,read_range(paths[k],start,length),
                                dict(layout=kind,source_byte=start)))
    with paths['RUNQ_S19_TABLE'].open('rb') as f:
        magic,bound=struct.unpack('<II',f.read(8))
        check(magic==0x53313931,'unexpected SiLU format')
        for mode in range(3):
            grid,bits,frac,out_bits,num=struct.unpack('<5I',f.read(20))
            out_fracs=struct.unpack('<28I',f.read(112))
            addr=f.tell()
            data=f.read(4*num)
        files.append(write_bytes(folder,'silu.bin',data,dict(source_byte=addr,grid=grid,
                     signed=True,bits=bits,frac=frac,bound=bound,length=num,
                     per_layer_output_fraction=out_fracs,output_width=out_bits,mode=mode)))
    return files

def gains(folder,a,paths):
    outputs=[]
    model=file(MODEL)
    check(digest(model)==BIND['sha256'][MODEL],'use the pinned checkpoint')
    with paths['-c'].open() as f:
        formats=list(csv.DictReader(f))
    for block,entry in [('att_rmsnorm_compute','attention_norm'),('ffn_rmsnorm_compute','ffn_norm')]:
        r=next(x for x in formats if x['block']==block and int(x['layer'])==a.layer)
        step=float(r['weight_step'])
        lo,hi=[round(float(r['weight_'+t])/step) for t in ('min','max')]
        addr=layout()['entries'][entry]['offset']+4*3072*a.layer
        raw=read_range(model,addr,3072*4)
        def quant(v):
            y=v/step
            q=math.floor(abs(y)+0.5)*(-1 if y<0 else 1)
            return min(hi,max(lo,q))
        codes=[quant(x) for x, in struct.iter_unpack('<f',raw)]
        outputs.append(words(folder,entry+'.bin',codes,dict(source_byte=addr,step=step,
            layer=a.layer,word='signed 32-bit container',limits=[lo,hi]),signed=True))
    final=paths['RUNQ_F25_TABLE'].read_text().splitlines()
    params=[list(map(int,row.split(','))) for row in final[:8]]
    values=[int(t) for t in final[9:]]
    check(len(values)==3072,'final gain count')
    outputs.append(words(folder,'final_norm.bin',values,dict(stages=params,epsilon_code=int(final[8])),signed=True))
    return outputs

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('kind',choices=('layout','row','luts','gains','rsqrt'))
    ap.add_argument('--config',choices=CONFIGS[1:],default='static_kv10')
    ap.add_argument('--tensor',choices=('Wq','Wk','Wv','Wo','W1','W2','W3','token','classifier'),default='Wq')
    ap.add_argument('--layer',type=int,choices=range(28),default=1)
    ap.add_argument('--row',type=int,default=0)
    ap.add_argument('--name',default='first')
    a=ap.parse_args()
    if a.kind=='layout':
        print(json.dumps(layout(),indent=2));return
    check(a.name.isascii() and a.name.replace('-','').replace('_','').isalnum(),'invalid job name')
    folder=ROOT/'work/images'/a.name/a.config/a.kind
    if a.kind=='row':folder=folder/f'{a.tensor}-l{a.layer}-r{a.row}'
    if a.kind=='gains':folder=folder/f'layer{a.layer}'
    folder.mkdir(parents=True,exist_ok=False)
    r=get_layer(a.config,a.layer)
    paths=table_paths(a.config)
    if a.kind=='row':items=[row_image(folder,a,paths,r)]
    elif a.kind=='luts':items=nonlinearity(folder,paths)
    elif a.kind=='rsqrt':items=[words(folder,'rsqrt.bin',rms_table(),dict(fraction=23,entry_bits=24,word_bits=32))]
    else:items=gains(folder,a,paths)
    desc=dict(configuration=a.config,endianness='little',files=items,layer_descriptor=r,
              checkpoint_sha256=BIND['sha256'][MODEL])
    (folder/'image.json').write_text(json.dumps(desc,indent=2)+'\n')
    print(folder)

if __name__=='__main__':
    try:main()
    except (OSError,ValueError,StopIteration,struct.error) as exc:sys.exit('Image export stopped: '+str(exc))
