import cv2
import numpy as np
import serial
import time
import os
import logging

#Global variables
shiny_zone_ux = 264
shiny_zone_uy = 109
shiny_zone_lx = 312
shiny_zone_ly = 151

gender_zone_ux = 200
gender_zone_uy = 20
gender_zone_lx = 230
gender_zone_ly = 50

# --- CREATE ENCOUNTER LOG FOLDER ---
os.makedirs("encounters", exist_ok=True)
# --- LOGGING SETUP ---
# This creates a file called 'bot_history.log' and writes all data there
logging.basicConfig(
    filename='bot_history.log', 
    level=logging.INFO, 
    format='%(asctime)s - %(message)s', # Adds a timestamp to every line
    datefmt='%H:%M:%S'
)

# --- SHINY DETECTION COLORS (HSV) ---
# (HSV color bounds for detecting the yellow shiny star)
lower_yellow = np.array([20, 100, 150])
upper_yellow = np.array([35, 255, 255])

# --- GENDER DETECTION COLORS (HSV) ---
# Blue for the Male symbol (♂)
lower_blue = np.array([100, 150, 150])
upper_blue = np.array([130, 255, 255])
# Red/Pink for the Female symbol (♀)
lower_red1 = np.array([0, 150, 150])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([160, 150, 150])
upper_red2 = np.array([180, 255, 255])

# --- CONFIGURATION ---
# (COM port of your ESP32, e.g., 'COM6' on Windows, '/dev/ttyUSB0' on Linux)
ESP32_PORT = 'COM6'  
BAUD_RATE = 19200
CAMERA_INDEX = 0 # (Change if your computer has multiple webcams)

# --- CREATE ENCOUNTER LOG FOLDER ---
# (Ensures a folder called 'encounters' exists for saving screenshots)
os.makedirs("encounters", exist_ok=True)

# --- PACKET BUILDER & HARDWARE INTERFACE ---
# (These functions handle the communication with the ESP32 Vanilla Mode)
def calculate_crc8(data_bytes):
    crc = 0
    for byte in data_bytes:
        data = crc ^ byte
        for _ in range(8):
            if (data & 0x80) != 0:
                data = ((data << 1) ^ 0x07) & 0xFF
            else:
                data = (data << 1) & 0xFF
        crc = data
    return crc

def build_packet(byte0, byte1, byte2):
    # Vanilla Mode uses an 8-byte payload + CRC
    # 0x80 is the center position for joysticks in Vanilla Mode
    payload = [byte0, byte1, byte2, 0x80, 0x80, 0x80, 0x80, 0x00]
    crc = calculate_crc8(payload)
    payload.append(crc)
    return bytearray(payload)

# --- BUTTON DEFINITIONS ---
# (The built packets that will be sent to the ESP32 for button presses)
RELEASE =   build_packet(0x00, 0x00, 0x08) # Release all buttons
BTN_A =     build_packet(0x00, 0x04, 0x08)
BTN_B =     build_packet(0x00, 0x02, 0x08)
BTN_L_R =   build_packet(0x00, 0x30, 0x08) # L+R, needed for pairing
BTN_START = build_packet(0x02, 0x00, 0x08)
BTN_RESET = build_packet(0x00, 0x0F, 0x08) # A+B+START+SELECT reset combo

# D-Pad button packets
DPAD_UP =   build_packet(0x00, 0x00, 0x00)
DPAD_DOWN = build_packet(0x00, 0x00, 0x04)
DPAD_LEFT = build_packet(0x00, 0x00, 0x06)
DPAD_RIGHT= build_packet(0x00, 0x00, 0x02)

# --- CLASS DEFINITION FOR AUTOMATION ---
class ShinyAuto:
    def __init__(self, ser):
        self.ser = ser
        self.last_press_time = 0
        self.last_debug_time = 0  # (Timer to throttle console output)
        self.wait_start_time = 0
        self.reset_count = 2698   # (Your starting reset count)
        self.state = "PHASE_1_BOOT"
        
        # --- NEW: STAT TRACKERS ---
        # (HUD Memory slots to display on-screen)
        self.last_nature = "Waiting..."
        self.last_gender = "Waiting..."
        # (Session dictionaries to count what we see)
        # STAT TRACKERS ---
        self.genders_seen = {'Male': 2218, 'Female': 311}
        self.natures_seen = {
            'Audaz/Brave': 120,
            'Pícara/Naughty': 121,
            'Serena/Calm': 118,
            'Alegre/Jolly': 118,
            'Miedosa/Timid': 111,
            'Plácida/Relaxed': 111,
            'Ingenua/Naive': 110,
            'Cauta/Careful': 108,
            'Agitada/Impish': 105,
            'Firme/Adamant': 105,
            'Alocada/Rash': 105,
            'Mansa/Quiet': 105,
            'Afable/Mild': 106,
            'Floja/Lax': 102,
            'Osada/Bold': 102,
            'Huraña/Lonely': 98,
            'Dócil/Docile': 99,
            'Grosera/Sassy': 93,
            'Activa/Hasty': 89,
            'Rara/Quirky': 90,
            'Fuerte/Hardy': 86,
            'Tímida/Bashful': 86,
            'Seria/Serious': 85,
            'Modesta/Modest': 80,
            'Amable/Gentle': 76
        }
        
    def send(self, packet, label, hold=0.1, wait=0.1):
        # Sends a button packet to the ESP32
        logging.info(f"[{self.state}] -> {label}")
        self.ser.write(packet)
        time.sleep(hold)
        self.ser.write(RELEASE)
        time.sleep(wait)
        self.last_press_time = time.time()

    def check(self, gray, template, name, threshold=0.80, do_debug=False):
        # Helper to do visual matching against a template image
        if template is None: return False
        res = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
        score = np.max(res)
        
        # Throttled debug output
        if do_debug:
            logging.info(f"  -> Scanning for '{name}'... Score: {score:.2f} (Needs {threshold})")
            
        return score > threshold

    def get_best_match(self, gray, template_dict, threshold=0.85):
        # Scans a dictionary of templates and returns the name of the best match
        best_name = "Unknown"
        best_score = 0
        for name, tmp in template_dict.items():
            if tmp is None: continue
            res = cv2.matchTemplate(gray, tmp, cv2.TM_CCOEFF_NORMED)
            score = np.max(res)
            # Find the match with the highest score that passes the threshold
            if score > threshold and score > best_score:
                best_score = score
                best_name = name
        return best_name

    def run(self, frame, gray, tmps, cap):
        curr_time = time.time()
        
        # --- DEBUG THROTTLE ---
        # Throttles debug print statements to once per second
        do_debug = False
        if curr_time - self.last_debug_time > 1.0:
            logging.info(f"\n--- Current State: {self.state} ---")
            do_debug = True
            self.last_debug_time = curr_time
        
        # --- AUTOMATION STATE MACHINE ---
          # PHASE 1: BOOTING & CLAIMING

        # ---------------------------------------------------------
        if self.state == "PHASE_1_BOOT":
            # Exit condition: Nickname screen
            if self.check(gray, tmps['nick'], "Nickname Screen", 0.75, do_debug):
                self.send(BTN_B, "DECLINE NICKNAME", wait=0.5)
                self.state = "PHASE_2_OVERWORLD"
            # Visual Confirmation: Load Game Menu
            elif self.check(gray, tmps['load'], "Load Game Menu", 0.70, do_debug):
                if curr_time - self.last_press_time > 0.6:
                    self.send(BTN_A, "CONTINUE SAVE")
            # Visual Confirmation: Title Screen
            elif self.check(gray, tmps['title'], "Title Screen", 0.80, do_debug):
                if curr_time - self.last_press_time > 0.6:
                    self.send(BTN_A, "PRESS START")
            # Default fallback: Mash A to get through all menus
            elif curr_time - self.last_press_time > 0.6:
                self.send(BTN_A, "MASH A")
        # ---------------------------------------------------------
        # PHASE 2: CLEAR TEXT 
        # ---------------------------------------------------------
        elif self.state == "PHASE_2_OVERWORLD":
            if self.check(gray, tmps['rival'], "Rival in Lab", 0.90, do_debug): 
                logging.info("Overworld ready! Waiting 4.5s for text to vanish...")
                # Record the exact time we saw the rival
                self.wait_start_time = curr_time 
                # Move to our new waiting phase instead of sleeping!
                self.state = "PHASE_2_WAIT" 
            
            # Use B to clear all overworld dialogue boxes
            elif curr_time - self.last_press_time > 0.6:
                self.send(BTN_B, "CLEAR DIALOGUE")

        # ---------------------------------------------------------
        # PHASE 2_WAIT: NON-BLOCKING DELAY
        # ---------------------------------------------------------
        elif self.state == "PHASE_2_WAIT":
            # The video feed continues to update while we are in this state!
            # We just check if 4.5 seconds have passed since we saw the rival.
            if curr_time - self.wait_start_time > 4.5:
                self.send(BTN_START, "START BUTTON", wait=1.0)
                self.state = "PHASE_3_MENU"

        # ---------------------------------------------------------
        # PHASE 3: VISUAL MENU NAVIGATION
        # ---------------------------------------------------------
        elif self.state == "PHASE_3_MENU":
            
            # Wait 0.8 seconds between menu actions so animations can finish
            if curr_time - self.last_press_time > 0.8:
                
                # 1. Highest Priority: Do we see the DATOS sub-menu box?
                if self.check(gray, tmps['datos'], "Datos Sub-menu", 0.85, do_debug):
                    self.send(BTN_A, "OPEN SUMMARY", wait=0.1)
                    # ONLY move to Phase 4 after pressing A on DATOS!
                    self.wait_start_time = time.time() 
                    self.state = "PHASE_4_CHECK"
                
                # 2. Medium Priority: Are we in the Party screen? ("Elige un POKéMON.")
                elif self.check(gray, tmps['choose'], "Choose Pokemon", 0.85, do_debug):
                    self.send(BTN_A, "SELECT BULBASAUR", wait=0.1)

                # 3. Lowest Priority: Do we see the POKEMON Start Menu entry?
                elif self.check(gray, tmps['pokemon'], "Start Menu (Pokemon)", 0.85, do_debug):
                    self.send(BTN_A, "ENTER PARTY", wait=0.1)

        # ---------------------------------------------------------
        # PHASE 4: YELLOW PIXEL COLOR CHECK (Strictly Locked!)
        # ---------------------------------------------------------
        elif self.state == "PHASE_4_CHECK":
            # Wait 1.5s for the menu sliding animation
            if curr_time - self.last_press_time > 1.5:
                
                # Camera flushing: Ensures we have a current frame from the camera
                logging.info("Flushing camera buffer...")
                for _ in range(20): cap.read()
                
                ret, fresh_frame = cap.read()
                if not ret: return False
                # --- FIX: CROP 16:9 FEED TO 4:3 ---
                h, w = fresh_frame.shape[:2]
                crop_x = (w - int(h * (4 / 3))) // 2
                fresh_frame = fresh_frame[:, crop_x : w - crop_x]
                # ----------------------------------
                # Resize the fresh frame to match our coordinate math
                fresh_frame = cv2.resize(fresh_frame, (640, 480))
                
                # --- AUTO-SAVE LOG: Screenshot of every encounter ---
                # This formats the number with leading zeros (e.g., encounter_0096.png)
                filename = f"encounters/encounter_{self.reset_count:04d}.png"
                cv2.imwrite(filename, fresh_frame)
                print(f"📸 Saved log: {filename}")
                # -----------------------------------------------------
                
                # --- SHINY ZONE COORDINATES ---
                # (Bounding box coordinates for the space above the Pokeball icon)
                # --- SHINY ZONE COORDINATES ---
                # Y1:Y2, X1:X2
                shiny_roi = fresh_frame[shiny_zone_uy:shiny_zone_ly, shiny_zone_ux:shiny_zone_lx]
                
                # Convert the Region of Interest to HSV color space
                hsv = cv2.cvtColor(shiny_roi, cv2.COLOR_BGR2HSV)
                # Apply the mask: isolate only pixels that fall within the yellow bounds
                yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
                
                # Count the total number of non-zero (white) pixels in the mask
                yellow_pixels = cv2.countNonZero(yellow_mask)
                
                logging.info(f"  -> Scanning for Yellow Star Pixels... Found: {yellow_pixels} (Needs > 20)")
                
                # --- THE FINAL CHECK: If enough yellow pixels are present, it's a shiny! ---
                if yellow_pixels > 20:
                    print(f"\n✨ SHINY DETECTED AFTER {self.reset_count} RESETS! ✨")
                    logging.info(f"\n✨ SHINY DETECTED AFTER {self.reset_count} RESETS! ✨")
                    return True # STOP AUTOMATION (Triggers the kill switch)
                
                # --- Otherwise, it's normal. Collect data and reset. ---
                else:
                    self.reset_count += 1
                    
                    # Create a gray frame of the Summary screen for in-game stats matching
                    fresh_gray = cv2.cvtColor(fresh_frame, cv2.COLOR_BGR2GRAY)
                    
                    # --- Collect and count the stats ---
                    # --- NEW: GENDER DETECTION (COLOR MASKING) ---
                    # 1. Crop the small box where the gender symbol appears
                    gender_roi = fresh_frame[gender_zone_uy:gender_zone_ly, gender_zone_ux:gender_zone_lx]
                    hsv_gender = cv2.cvtColor(gender_roi, cv2.COLOR_BGR2HSV)
                    
                    # 2. Check for Blue pixels (Male)
                    blue_mask = cv2.inRange(hsv_gender, lower_blue, upper_blue)
                    blue_pixels = cv2.countNonZero(blue_mask)
                    
                    # 3. Check for Red pixels (Female) - Red wraps around the HSV spectrum, so we combine two masks
                    red_mask1 = cv2.inRange(hsv_gender, lower_red1, upper_red1)
                    red_mask2 = cv2.inRange(hsv_gender, lower_red2, upper_red2)
                    red_mask = cv2.bitwise_or(red_mask1, red_mask2)
                    red_pixels = cv2.countNonZero(red_mask)
                    
                    # 4. Decide the gender based on which color has more than 10 pixels
                    if blue_pixels > 10:
                        gender = 'Male'
                    elif red_pixels > 10:
                        gender = 'Female'
                    else:
                        gender = 'Unknown'
                    # ------------------------------------------------
                    nature = self.get_best_match(fresh_gray, tmps['natures'], 0.85)
                    
                    # --- NEW: SAVE FOR HUD MEMORY ---
                    self.last_gender = gender
                    self.last_nature = nature
                    # --------------------------------
                    
                    # --- Increment the session counters ---
                    self.genders_seen[gender] = self.genders_seen.get(gender, 0) + 1
                    self.natures_seen[nature] = self.natures_seen.get(nature, 0) + 1
                    
                    # Throttled console output of current stats
                    logging.info(f"Encounter {self.reset_count} -> Gender: {gender} | Nature: {nature}")
                    logging.info(f"   [Current Session Totals] Natures: {self.natures_seen}")
                    logging.info(f"   [Current Session Totals] Genders: {self.genders_seen}")
                    # -------------------------

                    # Collect the stats and trigger a soft reset
                    logging.info("Normal Pokemon. Soft Resetting...")
                    self.send(BTN_RESET, "SOFT RESET (X+Y+A+B)", hold=0.5, wait=3.0)
                    self.state = "PHASE_1_BOOT" # Restart the state machine loop

# --- UI SETUP & MANUAL CONTROLS ---
# UI layout dictionary for manual mouse controls on the sidebar
# Format: {KEY: [x, y, w, h]} - coords relative to the 200x480 sidebar canvas
UI = {
    "MODE":  [10, 10, 180, 40], # Auto-mode toggle button
    "PAIR":  [10, 60, 180, 40], # Pair controller combo
    "UP":    [70, 110, 60, 40], "LEFT":  [10, 155, 60, 40],
    "RIGHT": [130, 155, 60, 40],"DOWN":  [70, 200, 60, 40],
    "START": [10, 250, 180, 40],"RESET": [10, 300, 180, 40], # Soft reset combo
    "B":     [20, 355, 70, 50], "A":     [110, 355, 70, 50]
}

ser = None
auto_mode = False # Start in manual mode

def send_manual(packet, hold=0.1):
    # Sends a manual button press packet if the serial port is open
    if ser:
        ser.write(packet)
        time.sleep(hold)
        ser.write(RELEASE)

def mouse_handler(event, x, y, flags, param):
    # Main mouse click handler for the combined window
    global auto_mode
    # Window structure: Frame(640) + Sidebar(200) + HUD(300) = 1140 total width
    # Check if the click is in the sidebar area (which contains all controls)
    # The current range from x=640 to x=840 is the original sidebar canvas.
    # Clicks to the right (x > 840) will safely fail to match any button.
    if event == cv2.EVENT_LBUTTONDOWN and x > 640:
        # Map absolute whole-window X to relative sidebar canvas X
        sx, sy = x - 640, y
        for key, (bx, by, bw, bh) in UI.items():
            # Check if the click coordinates match any button definition
            if bx <= sx <= bx + bw and by <= sy <= by + bh:
                # Handle button clicks based on the key
                if key == "MODE": auto_mode = not auto_mode # Toggle auto mode
                elif key == "PAIR":  send_manual(BTN_L_R, 1.5)
                elif key == "UP":    send_manual(DPAD_UP)
                elif key == "DOWN":  send_manual(DPAD_DOWN)
                elif key == "LEFT":  send_manual(DPAD_LEFT)
                elif key == "RIGHT": send_manual(DPAD_RIGHT)
                elif key == "START": send_manual(BTN_START)
                elif key == "RESET": send_manual(BTN_RESET)
                elif key == "A":     send_manual(BTN_A)
                elif key == "B":     send_manual(BTN_B)
                break # Exit the button loop

# --- MAIN LOOP ---
def main():
    global ser, auto_mode, shiny_zone_ux, shiny_zone_uy, shiny_zone_lx, shiny_zone_ly
    global gender_zone_ux, gender_zone_uy, gender_zone_lx, gender_zone_ly 
    # Try to connect to the ESP32
    try:
        ser = serial.Serial(ESP32_PORT, BAUD_RATE, timeout=1)
        time.sleep(2.5) 
        print("Initiating Vanilla Mode handshake...")
        logging.info("Initiating Vanilla Mode handshake...")
        # Send Vanilla Mode handshake packets
        ser.write(bytearray([0xFF])); time.sleep(0.1)
        ser.write(bytearray([0x44])); time.sleep(0.1)
        ser.write(bytearray([0xEE])); time.sleep(0.1)
        print("Hardware Handshake complete!")
    except Exception as e:
        print(f"Error opening serial port: {e}")
        return

    # Start camera capture
    cap = cv2.VideoCapture(CAMERA_INDEX)
    # Setup the named window and its mouse callback
    cv2.namedWindow('Control Center')
    cv2.setMouseCallback('Control Center', mouse_handler)
    
    # Create the automation bot instance
    bot = ShinyAuto(ser)
    
    # --- LOAD DICTIONARY OF SCREENSHOT TEMPLATES ---
    # These grayscale templates are used for visual matching against the game feed.
    # Accents are removed from filenames to prevent potential string encoding issues.
    tmps = {
        'title':   cv2.imread('1_title_screen_leaf_green.png', 0),
        'load':    cv2.imread('2_load_game.png', 0),
        'nick':    cv2.imread('3_nickname_leaf_green.png', 0),
        'rival':   cv2.imread('4_rival_next_to_red.png', 0),
        'pokemon': cv2.imread('5_Pokemon.png', 0),
        'choose':  cv2.imread('6_elige_pokemon.png', 0),
        'datos':   cv2.imread('7_datos.png', 0),     
        'info':    cv2.imread('8_info_pokemon.png', 0),
        
        # --- SUB-DICTIONARIES FOR STAT TEMPLATES ---
        'genders': {
            'Male':   cv2.imread('gender_male.png', 0),
            'Female': cv2.imread('gender_female.png', 0)
        },
        'natures': {
            'Activa/Hasty':   cv2.imread('natures_folder/nature_activa.png', 0),
            'Huraña/Lonely':  cv2.imread('natures_folder/nature_hurana.png', 0),
            'Afable/Mild':    cv2.imread('natures_folder/nature_afable.png', 0),
            'Ingenua/Naive':  cv2.imread('natures_folder/nature_ingenua.png', 0),
            'Agitada/Impish': cv2.imread('natures_folder/nature_agitada.png', 0),
            'Mansa/Quiet':    cv2.imread('natures_folder/nature_mansa.png', 0),
            'Alegre/Jolly':   cv2.imread('natures_folder/nature_alegre.png', 0),
            'Miedosa/Timid':  cv2.imread('natures_folder/nature_miedosa.png', 0),
            'Alocada/Rash':   cv2.imread('natures_folder/nature_alocada.png', 0),
            'Modesta/Modest': cv2.imread('natures_folder/nature_modesta.png', 0),
            'Amable/Gentle':  cv2.imread('natures_folder/nature_amable.png', 0),
            'Osada/Bold':     cv2.imread('natures_folder/nature_osada.png', 0),
            'Audaz/Brave':    cv2.imread('natures_folder/nature_audaz.png', 0),
            'Pícara/Naughty': cv2.imread('natures_folder/nature_picara.png', 0),
            'Cauta/Careful':  cv2.imread('natures_folder/nature_cauta.png', 0),
            'Plácida/Relaxed':cv2.imread('natures_folder/nature_placida.png', 0),
            'Dócil/Docile':   cv2.imread('natures_folder/nature_docil.png', 0),
            'Rara/Quirky':    cv2.imread('natures_folder/nature_rara.png', 0),
            'Firme/Adamant':  cv2.imread('natures_folder/nature_firme.png', 0),
            'Serena/Calm':    cv2.imread('natures_folder/nature_serena.png', 0),
            'Floja/Lax':      cv2.imread('natures_folder/nature_floja.png', 0),
            'Seria/Serious':  cv2.imread('natures_folder/nature_seria.png', 0),
            'Fuerte/Hardy':   cv2.imread('natures_folder/nature_fuerte.png', 0),
            'Tímida/Bashful': cv2.imread('natures_folder/nature_timida.png', 0),
            'Grosera/Sassy':  cv2.imread('natures_folder/nature_grosera.png', 0)
        }
    }
    
    # --- The core continuous loop ---
    while True:
        # Read the current frame from the camera
        ret, frame = cap.read()
        if not ret: 
            logging.info("Failed to get frame from camera. Exiting.")
            break
        # --- FIX: CROP 16:9 FEED TO 4:3 ---
        h, w = frame.shape[:2]
        crop_x = (w - int(h * (4 / 3))) // 2
        frame = frame[:, crop_x : w - crop_x]
        # ----------------------------------
        # Process every frame on a fixed canvas size
        frame = cv2.resize(frame, (640, 480))
        # Grayscale version for visual matching
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # --- RUN THE AUTOMATION BOT ---
        if auto_mode:
            # Pass all data dictionaries to the bot to process
            found = bot.run(frame, gray, tmps, cap)
            # Kill Switch: If shiny is found, bot returns True and we kill auto mode
            if found: auto_mode = False

        # --- DRAW THE UI SIDEBAR CANVAS (200x480) ---
        # Initialize a dark gray sidebar canvas
        sidebar = np.zeros((480, 200, 3), dtype=np.uint8) + 45
        # Draw UI buttons and counters onto the sidebar canvas
        for key, (x, y, w, h) in UI.items():
            # Set default background color and special colors for specific keys
            color = (60, 60, 60) # Standard dark gray
            if key == "MODE": color = (0, 160, 0) if auto_mode else (0, 0, 160) # Green/Red for auto toggle
            elif key == "PAIR": color = (140, 140, 0) # Gold
            elif key == "A": color = (0, 140, 0) # Green
            elif key == "B": color = (0, 0, 140) # Red
            elif key == "RESET": color = (40, 40, 180) # Reddish-Purple
            
            # Draw the button's background rectangle
            cv2.rectangle(sidebar, (x, y), (x+w, y+h), color, -1)
            # Draw a light border around the button
            cv2.rectangle(sidebar, (x, y), (x+w, y+h), (200, 200, 200), 1)
            # Draw the button text
            cv2.putText(sidebar, key, (x+5, y+25), 1, 1, (255,255,255), 1)

        # Draw the main Cyan 'RESETS' counter at the bottom of the sidebar
        cv2.putText(sidebar, f"RESETS: {bot.reset_count}", (10, 440), 1, 1.2, (0, 255, 255), 2)
        
        # Draw the clean state name below the reset counter
        state_display = bot.state.replace("PHASE_", "") # Format state string nicely
        cv2.putText(sidebar, f"{state_display}", (10, 470), 1, 0.9, (200, 200, 200), 1)

        # --- DRAW THE SHINY ZONE VISUAL AIDS ---
        cv2.rectangle(frame, (shiny_zone_ux, shiny_zone_uy), (shiny_zone_lx, shiny_zone_ly), (0, 0, 0), 2)
        cv2.putText(frame, "<star check>", (shiny_zone_ux -20, shiny_zone_uy -5), 1, 1.2, (0, 0, 255), 2)

        # --- NEW: DRAW THE in-game data center canvas (300x480) ---
        hud_panel = np.zeros((480, 300, 3), dtype=np.uint8) + 40  
        cv2.putText(hud_panel, "ENCOUNTER DATA", (10, 30), 1, 1.3, (200, 255, 200), 2) 
        cv2.rectangle(hud_panel, (10, 45), (290, 470), (200, 200, 200), 1) 

        # --- Fix Accents for OpenCV Display ---
        clean_last = bot.last_nature.replace('í','i').replace('ñ','n').replace('á','a').replace('ó','o').replace('é','e')
        
        # Draw the Last Encounter stats
        cv2.putText(hud_panel, f"LAST: {clean_last}", (20, 70), 1, 1.2, (255, 255, 255), 1)
        cv2.putText(hud_panel, f"GENDER: {bot.last_gender}", (20, 95), 1, 1.2, (255, 255, 255), 1)
        
        # Draw the running session gender totals
        m_count = bot.genders_seen.get('Male', 0)
        f_count = bot.genders_seen.get('Female', 0)
        cv2.putText(hud_panel, f"SESSION -> M: {m_count} | F: {f_count}", (20, 120), 1, 1.0, (200, 255, 200), 1)

        # --- NEW: DRAW THE NATURES LIST ---
        cv2.putText(hud_panel, "-- NATURES --", (20, 145), 1, 1.0, (0, 255, 0), 1)
        
        # Sort natures from highest count to lowest count
        sorted_natures = sorted(bot.natures_seen.items(), key=lambda x: x[1], reverse=True)
        
        # Draw each nature dynamically
        y_offset = 160
        for name, count in sorted_natures:
            # Fix accents for the list display
            clean_name = name.replace('í','i').replace('ñ','n').replace('á','a').replace('ó','o').replace('é','e')
            
            # Draw the text (using smaller font size 0.9 to fit the whole list)
            cv2.putText(hud_panel, f"{clean_name}: {count}", (20, y_offset), 1, 1, (152, 251, 152), 1)
            
            # Move down 12 pixels for the next line
            y_offset += 13 
            
            # Safety check: stop drawing if we hit the bottom of the box
            if y_offset > 465:
                break
        # -----------------------------------------------------------------------------------------

        # --- FINAL IMAGE STACKING & DISPLAY ---
        # Stack the Game Feed, Sidebar, and new HUD panel horizontally
        # [frame] + [sidebar] + [hud_panel] = [combined_window]
        combined = np.hstack((frame, sidebar, hud_panel))
        
        # Display the final composed multi-panel window
        cv2.imshow('Control Center', combined)
        
        # --- KEYBOARD LISTENERS & LIVE CALIBRATION ---
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): 
            break

        elif key in [ord('0'), ord('1'), ord('2'), ord('3'), ord('4'), ord('5'), ord('6'), ord('7'), ord('8'), ord('9')]:
            # --- SHINY ZONE CALIBRATION (KEY 9) ---
            if key == ord('9'):
                print("\n--- SHINY ZONE CALIBRATION ---")
                print("Drag a box over the empty space above the Pokeball, then press ENTER.")
                
                
                roi = cv2.selectROI("Snipping Tool", frame, showCrosshair=True, fromCenter=False)
                cv2.destroyWindow("Snipping Tool")
                
                if roi[2] > 0 and roi[3] > 0:
                    # roi returns (x, y, width, height)
                    shiny_zone_ux = int(roi[0])
                    shiny_zone_uy = int(roi[1])
                    shiny_zone_lx = int(roi[0] + roi[2])
                    shiny_zone_ly = int(roi[1] + roi[3])
                    print(f"✅ Success! New Shiny Zone active.")
                    print(f"⚠️ IMPORTANT: Update the top of your script with these numbers later:")
                    print(f"shiny_zone_ux = {shiny_zone_ux}")
                    logging.info(f"shiny_zone_ux = {shiny_zone_ux}")
                    print(f"shiny_zone_uy = {shiny_zone_uy}")
                    logging.info(f"shiny_zone_uy = {shiny_zone_uy}")
                    print(f"shiny_zone_lx = {shiny_zone_lx}")
                    logging.info(f"shiny_zone_lx = {shiny_zone_lx}")
                    print(f"shiny_zone_ly = {shiny_zone_ly}")
                    logging.info(f"shiny_zone_ly = {shiny_zone_ly}")
                else:
                    print("❌ Capture cancelled.")
            # --- GENDER ZONE CALIBRATION (KEY 0) ---
            # --- GENDER ZONE CALIBRATION (KEY 0) ---
            elif key == ord('0'):
                print("\n--- GENDER ZONE CALIBRATION ---")
                print("Drag a tight box around the Male/Female symbol next to the name, then press ENTER.")

                roi = cv2.selectROI("Snipping Tool", frame, showCrosshair=True, fromCenter=False)
                cv2.destroyWindow("Snipping Tool")

                if roi[2] > 0 and roi[3] > 0:
                    gender_zone_ux = int(roi[0])
                    gender_zone_uy = int(roi[1])
                    gender_zone_lx = int(roi[0] + roi[2])
                    gender_zone_ly = int(roi[1] + roi[3])
                    print(f"Success! New Gender Zone active.")
                    print(f"IMPORTANT: Update your script with these numbers later:")
                    print(f"gender_zone_ux = {gender_zone_ux} | gender_zone_uy = {gender_zone_uy}")
                    print(f"gender_zone_lx = {gender_zone_lx} | gender_zone_ly = {gender_zone_ly}")
                else:
                    print("Capture cancelled.")  
            # --- TEMPLATE CALIBRATION (KEYS 1-8) ---    
            else:
                map_dict = {
                    ord('1'): ('title', '1_title_screen_leaf_green.png'),
                    ord('2'): ('load', '2_load_game.png'),
                    ord('3'): ('nick', '3_nickname_leaf_green.png'),
                    ord('4'): ('rival', '4_rival_next_to_red.png'),
                    ord('5'): ('pokemon', '5_Pokemon.png'),
                    ord('6'): ('choose', '6_elige_pokemon.png'),
                    ord('7'): ('datos', '7_datos.png'),         
                    ord('8'): ('info', '8_info_pokemon.png')
                }
                tmp_key, filename = map_dict[key]

                print(f"\n--- CALIBRATION MODE ---")
                print(f"Target: {tmp_key.upper()}")
                print("Drag a box over the text/icon, then press ENTER to save (or 'c' to cancel).")
                
                roi = cv2.selectROI("Snipping Tool", frame, showCrosshair=True, fromCenter=False)
                cv2.destroyWindow("Snipping Tool")
                
                if roi[2] > 0 and roi[3] > 0:
                    # Crop the grayscale frame using the selected coordinates
                    snippet = gray[int(roi[1]):int(roi[1]+roi[3]), int(roi[0]):int(roi[0]+roi[2])]
                    # Overwrite the old image file
                    cv2.imwrite(filename, snippet)
                    # Instantly update the bot's live memory dictionary
                    tmps[tmp_key] = snippet
                    print(f"Success! Saved and loaded new template: {filename}")
                else:
                    print("Capture cancelled.")
                    
            # Flush the camera buffer so the game feed catches up to real-time
            print("Catching up to live feed...")
            for _ in range(15): cap.read()

    # --- SCRIPT CLEANUP ---
    # Release camera and close serial port safely
    cap.release()
    ser.close()
    cv2.destroyAllWindows()
    print("\nProgram quit safely. Good luck!")

if __name__ == "__main__":
    main()