import cv2
import numpy as np
import os
import glob

# Helper function to safely load templates only if they exist
def load_template(path):
    if os.path.exists(path):
        return cv2.imread(path, 0)
    return None

def get_best_match(gray, template_dict, threshold=0.80):
    best_name = "Unknown"
    best_score = 0
    for name, tmp in template_dict.items():
        if tmp is None: continue
        res = cv2.matchTemplate(gray, tmp, cv2.TM_CCOEFF_NORMED)
        score = np.max(res)
        if score > threshold and score > best_score:
            best_score = score
            best_name = name
    return best_name

def main():
    print("Loading templates...")
    
    # --- LOAD TEMPLATES SAFELY ---
    tmps = {
        'genders': {
            'Male':   load_template('gender_male.png'),
            'Female': load_template('gender_female.png')
        },
        'natures': {
            'Activa (Hasty)':   load_template('nature_activa.png'),
            'Huraña (Lonely)':  load_template('nature_hurana.png'),
            'Afable (Mild)':    load_template('nature_afable.png'),
            'Ingenua (Naive)':  load_template('nature_ingenua.png'),
            'Agitada (Impish)': load_template('nature_agitada.png'),
            'Mansa (Quiet)':    load_template('nature_mansa.png'),
            'Alegre (Jolly)':   load_template('nature_alegre.png'),
            'Miedosa (Timid)':  load_template('nature_miedosa.png'),
            'Alocada (Rash)':   load_template('nature_alocada.png'),
            'Modesta (Modest)': load_template('nature_modesta.png'),
            'Amable (Gentle)':  load_template('nature_amable.png'),
            'Osada (Bold)':     load_template('nature_osada.png'),
            'Audaz (Brave)':    load_template('nature_audaz.png'),
            'Pícara (Naughty)': load_template('nature_picara.png'),
            'Cauta (Careful)':  load_template('nature_cauta.png'),
            'Plácida (Relaxed)':load_template('nature_placida.png'),
            'Dócil (Docile)':   load_template('nature_docil.png'),
            'Rara (Quirky)':    load_template('nature_rara.png'),
            'Firme (Adamant)':  load_template('nature_firme.png'),
            'Serena (Calm)':    load_template('nature_serena.png'),
            'Floja (Lax)':      load_template('nature_floja.png'),
            'Seria (Serious)':  load_template('nature_seria.png'),
            'Fuerte (Hardy)':   load_template('nature_fuerte.png'),
            'Tímida (Bashful)': load_template('nature_timida.png'),
            'Grosera (Sassy)':  load_template('nature_grosera.png')
        }
    }

    # Initialize counters
    genders_seen = {}
    natures_seen = {}
    
    # Get all PNG files in the encounters folder
    image_files = glob.glob("encounters/*.png")
    total_images = len(image_files)
    
    if total_images == 0:
        print("No images found in the 'encounters' folder!")
        return

    print(f"Starting scan of {total_images} encounters. This might take a minute...\n")

    for i, file_path in enumerate(image_files, 1):
        # Load the saved screenshot in grayscale
        gray = cv2.imread(file_path, 0)
        
        if gray is None:
            continue
            
        # Scan for Gender and Nature
        gender = get_best_match(gray, tmps['genders'], 0.85)
        nature = get_best_match(gray, tmps['natures'], 0.85)
        
        # Add to counters
        genders_seen[gender] = genders_seen.get(gender, 0) + 1
        natures_seen[nature] = natures_seen.get(nature, 0) + 1
        
        # Print progress every 100 images so you know it hasn't frozen
        if i % 100 == 0:
            print(f"Processed {i}/{total_images} images...")

    # --- PRINT FINAL RESULTS ---
    print("\n" + "="*40)
    print("📊 FINAL ENCOUNTER STATISTICS 📊")
    print("="*40)
    
    print("\n--- GENDERS ---")
    for g, count in sorted(genders_seen.items(), key=lambda x: x[1], reverse=True):
        print(f"{g}: {count}")
        
    print("\n--- NATURES ---")
    for n, count in sorted(natures_seen.items(), key=lambda x: x[1], reverse=True):
        print(f"{n}: {count}")
    print("="*40)

if __name__ == "__main__":
    main()