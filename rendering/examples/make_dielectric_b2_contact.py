"""Same-scale three-stage film sheets; crops only, no image enhancement.

Decoded-video diagnostics include physical motion, aliasing, sampling and codec
changes. They are deliberately not labelled temporal noise or Q07 denoising.
"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw,ImageFont
from _dielectric_b2_io import CompactStore


SELECTED = (0,75,150,225,299)
STAGES = ('raw','mean','denoised')


def decode(movie,rectangles):
    command = ['ffmpeg','-v','error','-xerror','-i',str(movie),'-an','-f','rawvideo','-pix_fmt','rgb24','-fps_mode','passthrough','pipe:1']
    process = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    kept = {};previous = {};changes = {name:[] for name in rectangles};hashes = {}
    index = 0;frame_bytes = 960*540*3
    try:
        while True:
            data = process.stdout.read(frame_bytes)
            if not data:break
            if len(data)!=frame_bytes:raise RuntimeError('incomplete decoded RGB frame')
            image = np.frombuffer(data,np.uint8).reshape(540,960,3)
            if index in SELECTED:
                kept[index] = image.copy();hashes[str(index)] = hashlib.sha256(data).hexdigest()
            for name,(x0,y0,x1,y1) in rectangles.items():
                values = image[y0:y1,x0:x1].astype(np.float32)@np.array((.2126,.7152,.0722),np.float32)
                if name in previous:changes[name].append(float(np.mean(np.abs(values-previous[name]))))
                previous[name] = values
            index += 1
        errors = process.stderr.read()
        if process.wait()!=0:raise RuntimeError(errors.decode(errors='replace'))
    finally:
        if process.poll() is None:process.kill();process.wait()
        process.stdout.close();process.stderr.close()
    if index!=300:raise RuntimeError(f'expected300 decoded frames, found{index}')
    return kept,dict(decoded_frames=index,selected_frame_rgb_sha256=hashes,
        fixed_screen_roi_mean_absolute_display_code_changes=changes,
        diagnostic_scope='8-bit display-code changes include physical motion, aliasing, MC and H264; no motion registration and not a pure-noise estimator')


def font(size):
    candidate = Path('C:/Windows/Fonts/arial.ttf')
    return ImageFont.truetype(str(candidate),size) if candidate.exists() else ImageFont.load_default()


def png(image):
    stream = BytesIO();image.save(stream,format='PNG');return stream.getvalue()


def full_sheet(frames,strength):
    row_height = 540+32
    sheet = Image.new('RGB',(2880,48+len(SELECTED)*row_height),(22,26,32))
    draw = ImageDraw.Draw(sheet);label = font(23)
    for column,title in enumerate(('Raw first batch','Native mean8 batches',f'OIDN strength{strength:g} of mean8 batches')):
        draw.text((column*960+12,10),title,font=label,fill='white')
    for row,index in enumerate(SELECTED):
        y = 48+row*row_height
        for column,stage in enumerate(STAGES):
            draw.text((column*960+12,y),f'Frame{index} / {index/30:.3f}s / decoded H264',font=label,fill='white')
            sheet.paste(Image.fromarray(frames[stage][index]),(column*960,y+32))
    return sheet


def roi_sheet(frames,rectangles,strength):
    scale = 4
    cell_width = max(bounds[2]-bounds[0] for bounds in rectangles.values())*scale
    cell_height = max(bounds[3]-bounds[1] for bounds in rectangles.values())*scale+28
    sheet = Image.new('RGB',(cell_width*3,48+len(SELECTED)*len(rectangles)*cell_height),(22,26,32))
    draw = ImageDraw.Draw(sheet);label = font(14)
    for column,title in enumerate(('Raw1','Mean8',f'OIDN8 a{strength:g}')):
        draw.text((column*cell_width+5,6),title+' / nearest4x',font=label,fill='white')
    row = 0
    for index in SELECTED:
        for name,(x0,y0,x1,y1) in rectangles.items():
            y = 48+row*cell_height
            for column,stage in enumerate(STAGES):
                draw.text((column*cell_width+5,y),f'F{index} {name}',font=label,fill='white')
                image = Image.fromarray(frames[stage][index][y0:y1,x0:x1])
                image = image.resize((image.width*scale,image.height*scale),Image.Resampling.NEAREST)
                sheet.paste(image,(column*cell_width,y+28))
            row += 1
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--captures',type=Path,required=True)
    args = parser.parse_args()
    root = args.captures
    configuration = json.loads((root/'film-run-configuration.json').read_text())
    store = CompactStore(root,maximum_bytes=configuration.get('maximum_new_bytes',150*1024*1024))
    protocol = configuration['protocol']
    strength = configuration.get('oidn_strength_requested',1.)
    spec = protocol['scenes']['film_frame0']
    highlights = spec['highlight_rois_xyxy'];details = spec['detail_display_rois_xyxy']
    rectangles = dict(highlights,**{name+'_detail':bounds for name,bounds in details.items()})
    frames = {};diagnostics = {}
    for stage in STAGES:
        store.check(1024*1024)
        movie = root/f'b2-{stage}-10s.mp4'
        frames[stage],diagnostics[stage] = decode(movie,rectangles)
        diagnostics[stage]['movie_sha256'] = hashlib.sha256(movie.read_bytes()).hexdigest()
    sheets = dict(full=store.write('contact-full.png',png(full_sheet(frames,strength))),
        highlights=store.write('contact-highlights.png',png(roi_sheet(frames,highlights,strength))),
        refracted_details=store.write('contact-details.png',png(roi_sheet(frames,details,strength))))
    store.json('contact-and-motion-diagnostics.json',dict(schema='phymeo-b2-contact-v1',sheets=sheets,frames=SELECTED,
        stages=diagnostics,roi_screen_coordinates=rectangles,
        source='same native output times; decode of each separately labelled H264 stage, not lossless HDR',
        display='all stages same fixed exposure1.5 and PBR-neutral/sRGB exactly once before encoding',
        denoised_pipeline=f'real full OIDN followed by global FP32 strength{strength:g} blend against native mean before exposure',
        enhancement='none; full view1:1, ROI crops4x nearest-neighbor, labels only',
        motion_compensation=False,physical_motion_separated_from_noise=False,temporal_denoising=False,
        review='check original lossless raw/mean/OIDN PNGs at0/150/299 separately; residual flicker requires conservative visual review; decoded display differences are not a temporal-noise pass gate'))
    print(json.dumps(dict(sheets=sheets,storage=store.check())))


if __name__=='__main__':main()
