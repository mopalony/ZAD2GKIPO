import requests
import numpy as np
import cv2
import matplotlib
matplotlib.use('TkAgg') 
import matplotlib.pyplot as plt
import sys
from typing import Optional, Tuple

IMAGE_URL = "https://images.pexels.com/photos/5608221/pexels-photo-5608221.jpeg"

SHADOW_THRESHOLD = 10
HIGHLIGHT_THRESHOLD = 10
CLIP_PERCENTAGE = 0.01

DEVIATION_MAJOR = 40 
DEVIATION_MINOR = 20  

CLAHE_CLIP_LIMIT = 3.0
CLAHE_TILE_SIZE = (8, 8)

def display_histogram(img_rgb: np.ndarray):
    R, G, B = cv2.split(img_rgb)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY) 
    
    hist_gray = cv2.calcHist([gray], [0], None, [256], [0, 256])
    
    color_histograms = [
        (cv2.calcHist([B], [0], None, [256], [0, 256]), 'blue', 'Niebieski (B)'),
        (cv2.calcHist([G], [0], None, [256], [0, 256]), 'green', 'Zielony (G)'),
        (cv2.calcHist([R], [0], None, [256], [0, 256]), 'red', 'Czerwony (R)'),
    ]

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(hist_gray, color='black')
    plt.title('Histogram Ogólny (Skala Szarości)')
    plt.xlabel('Poziom Jasności (0-255)')
    plt.ylabel('Liczba Pikseli')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend() 

    plt.subplot(1, 2, 2)
    
    for hist, color, label in color_histograms:
        plt.plot(hist, color=color, label=label)
        
    plt.title('Histogramy Kanałów RGB')
    plt.xlabel('Poziom Jasności (0-255)')
    plt.ylabel('Liczba Pikseli')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend() 
    
    plt.tight_layout()
    plt.show()

def evaluate_quality(img_rgb: np.ndarray) -> Tuple[bool, int]:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY) 
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    total_pixels = img_rgb.shape[0] * img_rgb.shape[1]
    
    shadow_clip_count = np.sum(hist[:SHADOW_THRESHOLD])
    shadow_clip_percent = (shadow_clip_count / total_pixels) * 100
    highlight_clip_count = np.sum(hist[256 - HIGHLIGHT_THRESHOLD:])
    highlight_clip_percent = (highlight_clip_count / total_pixels) * 100
    
    intensity_levels = np.arange(256)
    weighted_sum = np.sum(hist * intensity_levels)
    exposure_centroid = weighted_sum / total_pixels if total_pixels > 0 else 0

    quality_score = 100
    feedback = []
    clip_threshold_val = CLIP_PERCENTAGE * 100
    optimal_centroid = 128
    
    if shadow_clip_percent > clip_threshold_val:
        quality_score -= 20
        feedback.append(f"Wada: Obcięcie Cieni ({shadow_clip_percent:.2f}% pikseli jest zbyt ciemnych).")
        
    if highlight_clip_percent > clip_threshold_val:
        quality_score -= 20
        feedback.append(f"Wada: Obcięcie Świateł ({highlight_clip_percent:.2f}% pikseli jest zbyt jasnych).")

    deviation = abs(exposure_centroid - optimal_centroid)
    
    if deviation > DEVIATION_MAJOR: 
        quality_score -= 15
        feedback.append(f"Wada: Duże Przesunięcie Ekspozycji (Środek: {exposure_centroid:.2f}).")
            
    elif deviation > DEVIATION_MINOR:
        quality_score -= 5
        feedback.append(f"Uwaga: Drobne Przesunięcie Ekspozycji (Środek: {exposure_centroid:.2f}).")

    quality_score = max(0, quality_score) 

    final_assessment = ""
    if quality_score == 100:
        final_assessment = "Bardzo dobra jakość."
    elif quality_score >= 80:
        final_assessment = "Dobra jakość, drobne uwagi."
    else:
        final_assessment = "**Niska jakość. Wymagana poprawa.**"
        
    print("\n--- Ocena Jakości Zdjęcia (na podstawie Histogramu) ---")
    print(f"Ocena końcowa: {quality_score}/100 - {final_assessment}")
    if feedback:
        print("Szczegóły:")
        for line in feedback:
            print(f"- {line}")
    else:
        print("- Histogram dobrze zbalansowany.")
        
    is_defective = quality_score < 80
    return is_defective, quality_score

def enhance_image(img_rgb: np.ndarray, is_defective: bool) -> Optional[np.ndarray]:
    if not is_defective:
        print("\n--- Poprawa Jakości ---")
        print("Obraz oceniony jako wystarczająco dobry; pomijam korekcję.")
        return None

    print("\n--- Poprawa Jakości ---")
    print("Obraz wadliwy. Stosowanie adaptacyjnego wyrównywania histogramu (CLAHE)...")
    
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_SIZE)
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    
    enhanced_img = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)

    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.imshow(img_rgb)
    plt.title('Oryginał')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(enhanced_img)
    plt.title('Poprawiony (CLAHE)')
    plt.axis('off')
    
    plt.show()
    print("\n--- Ponowna Ocena Poprawionego Obrazu ---")
    
    evaluate_quality(enhanced_img) 
    
    return enhanced_img

def fetch_and_decode_image(url: str, headers: dict) -> Optional[np.ndarray]:
    try:
        print(f"Pobieranie zdjęcia z: {url}")
        
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status() 

        image_array = np.frombuffer(response.content, np.uint8)
        img_bgr = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if img_bgr is None:
            raise ValueError("Nie udało się zdekodować obrazu. Sprawdź poprawność URL.")
        
        return img_bgr
    
    except requests.exceptions.HTTPError as errh:
        print(f"Błąd HTTP {errh.response.status_code}: Nie udało się pobrać URL. Szczegóły: {errh}")
    except requests.exceptions.ConnectionError as errc:
        print(f"Błąd Połączenia: Nie udało się połączyć. Szczegóły: {errc}")
    except Exception as e:
        print(f"Wystąpił nieoczekiwany błąd podczas wczytywania zdjęcia: {e}")
        
    return None

def main():
    request_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    
    img_bgr = fetch_and_decode_image(IMAGE_URL, request_headers)
    
    if img_bgr is None:
        print("Zamykanie programu z powodu niepowodzenia wczytywania obrazu.", file=sys.stderr)
        return 1
    
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    display_histogram(img_rgb)
    
    is_defective, score = evaluate_quality(img_rgb)
    
    if is_defective:
        enhance_image(img_rgb, is_defective)

    return 0

if __name__ == "__main__":
    sys.exit(main())