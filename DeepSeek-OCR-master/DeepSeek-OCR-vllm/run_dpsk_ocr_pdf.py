import os
import fitz
import img2pdf
import io
import re
from tqdm import tqdm
from pathlib import Path
import torch
from concurrent.futures import ThreadPoolExecutor

if torch.version.cuda == '11.8':
    os.environ["TRITON_PTXAS_PATH"] = "/usr/local/cuda-11.8/bin/ptxas"
os.environ['VLLM_USE_V1'] = '0'
os.environ["CUDA_VISIBLE_DEVICES"] = '0'


from config import MODEL_PATH, PROMPT, SKIP_REPEAT, MAX_CONCURRENCY, NUM_WORKERS, CROP_MODE, BASE_SIZE

from PIL import Image, ImageDraw, ImageFont
import numpy as np
from deepseek_ocr import DeepseekOCRForCausalLM

from vllm.model_executor.models.registry import ModelRegistry

from vllm import LLM, SamplingParams
from process.ngram_norepeat import NoRepeatNGramLogitsProcessor
from process.image_process import DeepseekOCRProcessor

ModelRegistry.register_model("DeepseekOCRForCausalLM", DeepseekOCRForCausalLM)


llm = LLM(
    model=MODEL_PATH,
    hf_overrides={"architectures": ["DeepseekOCRForCausalLM"]},
    block_size=256,
    enforce_eager=False,
    trust_remote_code=True, 
    max_model_len=8192,
    swap_space=0,
    max_num_seqs=MAX_CONCURRENCY,
    tensor_parallel_size=1,
    gpu_memory_utilization=0.9,
    disable_mm_preprocessor_cache=True
)

logits_processors = [NoRepeatNGramLogitsProcessor(ngram_size=20, window_size=50, whitelist_token_ids= {128821, 128822})] #window for fast；whitelist_token_ids: <td>,</td>

sampling_params = SamplingParams(
    temperature=0.0,
    max_tokens=8192,
    logits_processors=logits_processors,
    skip_special_tokens=False,
    include_stop_str_in_output=True,
)


class Colors:
    RED = '\033[31m'
    GREEN = '\033[32m'
    YELLOW = '\033[33m'
    BLUE = '\033[34m'
    RESET = '\033[0m' 

def pdf_to_images_high_quality(pdf_path, dpi=144, image_format="PNG"):
    """
    pdf2images
    """
    images = []
    
    pdf_document = fitz.open(pdf_path)
    
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    
    for page_num in range(pdf_document.page_count):
        page = pdf_document[page_num]

        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        Image.MAX_IMAGE_PIXELS = None

        if image_format.upper() == "PNG":
            img_data = pixmap.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
        else:
            img_data = pixmap.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            if img.mode in ('RGBA', 'LA'):
                background = Image.new('RGB', img.size, (255, 255, 255))
                background.paste(img, mask=img.split()[-1] if img.mode == 'RGBA' else None)
                img = background
        
        images.append(img)
    
    pdf_document.close()
    return images

def pil_to_pdf_img2pdf(pil_images, output_path):

    if not pil_images:
        return
    
    image_bytes_list = []
    
    for img in pil_images:
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        img_buffer = io.BytesIO()
        img.save(img_buffer, format='JPEG', quality=95)
        img_bytes = img_buffer.getvalue()
        image_bytes_list.append(img_bytes)
    
    try:
        pdf_bytes = img2pdf.convert(image_bytes_list)
        with open(output_path, "wb") as f:
            f.write(pdf_bytes)

    except Exception as e:
        print(f"error: {e}")



def re_match(text):
    pattern = r'(<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>)'
    matches = re.findall(pattern, text, re.DOTALL)


    mathes_image = []
    mathes_other = []
    for a_match in matches:
        if '<|ref|>image<|/ref|>' in a_match[0]:
            mathes_image.append(a_match[0])
        else:
            mathes_other.append(a_match[0])
    return matches, mathes_image, mathes_other


def extract_coordinates_and_label(ref_text, image_width, image_height):


    try:
        label_type = ref_text[1]
        cor_list = eval(ref_text[2])
    except Exception as e:
        print(e)
        return None

    return (label_type, cor_list)


def draw_bounding_boxes(image, refs, jdx):

    image_width, image_height = image.size
    img_draw = image.copy()
    draw = ImageDraw.Draw(img_draw)

    overlay = Image.new('RGBA', img_draw.size, (0, 0, 0, 0))
    draw2 = ImageDraw.Draw(overlay)
    
    #     except IOError:
    font = ImageFont.load_default()

    img_idx = 0
    
    for i, ref in enumerate(refs):
        try:
            result = extract_coordinates_and_label(ref, image_width, image_height)
            if result:
                label_type, points_list = result
                
                color = (np.random.randint(0, 200), np.random.randint(0, 200), np.random.randint(0, 255))

                color_a = color + (20, )
                for points in points_list:
                    x1, y1, x2, y2 = points

                    x1 = int(x1 / 999 * image_width)
                    y1 = int(y1 / 999 * image_height)

                    x2 = int(x2 / 999 * image_width)
                    y2 = int(y2 / 999 * image_height)

                    if label_type == 'image':
                        try:
                            cropped = image.crop((x1, y1, x2, y2))
                            cropped.save(f"{OUTPUT_PATH}/images/{jdx}_{img_idx}.jpg")
                        except Exception as e:
                            print(e)
                            pass
                        img_idx += 1
                        
                    try:
                        if label_type == 'title':
                            draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
                            draw2.rectangle([x1, y1, x2, y2], fill=color_a, outline=(0, 0, 0, 0), width=1)
                        else:
                            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                            draw2.rectangle([x1, y1, x2, y2], fill=color_a, outline=(0, 0, 0, 0), width=1)

                        text_x = x1
                        text_y = max(0, y1 - 15)
                            
                        text_bbox = draw.textbbox((0, 0), label_type, font=font)
                        text_width = text_bbox[2] - text_bbox[0]
                        text_height = text_bbox[3] - text_bbox[1]
                        draw.rectangle([text_x, text_y, text_x + text_width, text_y + text_height], 
                                    fill=(255, 255, 255, 30))
                        
                        draw.text((text_x, text_y), label_type, font=font, fill=color)
                    except:
                        pass
        except:
            continue
    img_draw.paste(overlay, (0, 0), overlay)
    return img_draw


def process_image_with_refs(image, ref_texts, jdx):
    result_image = draw_bounding_boxes(image, ref_texts, jdx)
    return result_image


def process_single_image(image):
    """single image"""
    prompt_in = prompt
    cache_item = {
        "prompt": prompt_in,
        "multi_modal_data": {"image": DeepseekOCRProcessor().tokenize_with_images(images = [image], bos=True, eos=True, cropping=CROP_MODE)},
    }
    return cache_item


if __name__ == "__main__":
    from config import list_top_level_folders

    prompt = PROMPT
    BATCH_SIZE = 8 # get_auto_batch_size(base_batch=8)

    def get_auto_batch_size(base_batch=8, min_batch=2, max_batch=32, safety_margin=0.7):
        """Dynamically choose batch size based on GPU memory."""
        if not torch.cuda.is_available():
            print(f"{Colors.YELLOW}CUDA not available — using CPU-safe batch size {min_batch}.{Colors.RESET}")
            return min_batch
    
        try:
            free_mem, total_mem = torch.cuda.mem_get_info()
            free_gb = free_mem / 1024**3
            total_gb = total_mem / 1024**3
    
            usable_gb = free_gb * safety_margin
            est_per_image_gb = 1.0 if BASE_SIZE >= 1024 else 0.6
            auto_batch = int(usable_gb / est_per_image_gb)
            auto_batch = max(min(auto_batch, max_batch), min_batch)
    
            print(f"{Colors.BLUE}GPU memory detected: {free_gb:.1f} GB free / {total_gb:.1f} GB total{Colors.RESET}")
            print(f"{Colors.GREEN}→ Auto-selected batch size: {auto_batch}{Colors.RESET}")
            return auto_batch
    
        except Exception as e:
            print(f"{Colors.YELLOW}Could not query GPU memory ({e}); using base batch size {base_batch}.{Colors.RESET}")
            return base_batch


    print(f"{Colors.RED}Starting OCR processing...{Colors.RESET}")

    folders = list_top_level_folders('../../../content/PDF/Core-Curriculum')

    for folder in folders:
        INPUT_PATHS = []
        OUTPUT_PATH = folder.replace(
            '/content/PDF/','/content/MMD/'
        ).replace('.pdf', '.mmd')
    
        # ensure parent directories exist
        Path(OUTPUT_PATH).mkdir(parents=True, exist_ok=True)
        Path(f"{OUTPUT_PATH}/images").mkdir(parents=True, exist_ok=True)
        
        try:
            for root, dirs, files in os.walk(folder):
                for file in files:
                    if file.lower().endswith(('.pdf', '.jpg', '.jpeg', '.png')):
                        INPUT_PATHS.append(os.path.join(root, file))
        except Exception as e:
            print(f"Error accessing {folder}: {e}")
        
        if not INPUT_PATHS:
            print(f"No input files found in {folder}. Please check your path or file types.")
        else:
            print(f"Found {len(INPUT_PATHS)} input files.")
    
        # ===============================
        # 1️⃣ Load and convert PDFs to images
        # ===============================
        all_images = []
        file_map = []
        file_names = []
    
        print(f"{Colors.YELLOW}Step 1/4: Loading and converting PDFs...{Colors.RESET}")
        for file_idx, PATH in enumerate(INPUT_PATHS):
            file_name = os.path.basename(PATH)
            file_names.append(file_name)
    
            try:
                images = pdf_to_images_high_quality(PATH)
                if not images:
                    print(f"{Colors.RED}No pages found in {PATH}{Colors.RESET}")
                    continue
    
                for page_idx, img in enumerate(images):
                    all_images.append(img)
                    file_map.append((file_idx, page_idx))
    
                tqdm.write(f"{Colors.GREEN}✓ Loaded {len(images)} pages from {file_name}{Colors.RESET}")
    
            except Exception as e:
                tqdm.write(f"{Colors.RED}Error reading {PATH}: {e}{Colors.RESET}")
                continue
    
        print(f"{Colors.GREEN}Total pages loaded: {len(all_images)} across {len(INPUT_PATHS)} files.{Colors.RESET}")
    
        # ===============================
        # 2️⃣ Preprocess all images
        # ===============================
        print(f"{Colors.BLUE}Step 2/4: Preprocessing images...{Colors.RESET}")
        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
            all_inputs = list(tqdm(
                executor.map(process_single_image, all_images),
                total=len(all_images),
                desc="Image preprocessing",
                ncols=100
            ))
    
        # ===============================
        # 3️⃣ Batched model inference
        # ===============================
        print(f"{Colors.YELLOW}Step 3/4: Running model inference (batch size={BATCH_SIZE})...{Colors.RESET}")
        all_outputs = []
        num_batches = (len(all_inputs) + BATCH_SIZE - 1) // BATCH_SIZE
    
        for i in tqdm(range(0, len(all_inputs), BATCH_SIZE), desc="Generating batches", ncols=100):
            batch = all_inputs[i:i+BATCH_SIZE]
            batch_outputs = llm.generate(batch, sampling_params=sampling_params)
            all_outputs.extend(batch_outputs)
    
        print(f"{Colors.GREEN}Model inference complete. Total outputs: {len(all_outputs)}{Colors.RESET}")
    
        # ===============================
        # 4️⃣ Postprocessing & visualization
        # ===============================
        print(f"{Colors.BLUE}Step 4/4: Rendering and saving outputs...{Colors.RESET}")
        results_per_file = {idx: [] for idx in range(len(INPUT_PATHS))}
    
        for (file_idx, page_idx), output, image in zip(file_map, all_outputs, all_images):
            content = output.outputs[0].text
            if '<｜end▁of▁sentence｜>' in content:
                content = content.replace('<｜end▁of▁sentence｜>', '')
            elif SKIP_REPEAT:
                continue
            results_per_file[file_idx].append((page_idx, content, image))
    
        # Visual progress: per file postprocessing
        for file_idx, entries in enumerate(tqdm(results_per_file.values(), desc="Postprocessing documents", ncols=100)):
            if not entries:
                continue
            entries.sort(key=lambda x: x[0])
            base_name = os.path.splitext(file_names[file_idx])[0]
            
            # before writing files, make sure parent dir exists (robust)
            mmd_det_path = os.path.join(OUTPUT_PATH, f"{base_name}_det.mmd")
            mmd_path = os.path.join(OUTPUT_PATH, f"{base_name}.mmd")
            pdf_out_path = os.path.join(OUTPUT_PATH, f"{base_name}_layouts.pdf")

            # Ensure parent directory exists (handles nested paths)
            Path(mmd_det_path).parent.mkdir(parents=True, exist_ok=True)
    
            contents_det = ''
            contents = ''
            draw_images = []
    
            for jdx, (_, content, img) in enumerate(tqdm(entries, desc=f"Processing {file_names[file_idx]}", leave=False, ncols=90)):
                page_sep = '\n<--- Page Split --->\n'
                contents_det += content + page_sep
    
                matches_ref, matches_images, matches_other = re_match(content)
                result_image = process_image_with_refs(img, matches_ref, jdx)
                draw_images.append(result_image)
    
                for idx, a_match_image in enumerate(matches_images):
                    content = content.replace(a_match_image, f'![](images/{base_name}_{jdx}_{idx}.jpg)\n')
    
                for idx, a_match_other in enumerate(matches_other):
                    content = content.replace(a_match_other, '') \
                                     .replace('\\coloneqq', ':=') \
                                     .replace('\\eqqcolon', '=:') \
                                     .replace('\n\n\n\n', '\n\n') \
                                     .replace('\n\n\n', '\n\n')
    
                contents += content + page_sep
    
            with open(mmd_det_path, 'w', encoding='utf-8') as afile:
                afile.write(contents_det)
            with open(mmd_path, 'w', encoding='utf-8') as afile:
                afile.write(contents)
    
            pil_to_pdf_img2pdf(draw_images, pdf_out_path)
            tqdm.write(f"{Colors.GREEN}✓ Finished {file_names[file_idx]}{Colors.RESET}")

