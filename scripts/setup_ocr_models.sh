#!/bin/bash
#
# Setup OCR Models for pdf_oxide
#
# Downloads PaddleOCR ONNX models for OCR functionality.
# Recommended combination: V4 detection + V5 recognition (best English accuracy).
#
# Models are downloaded from HuggingFace:
# - Detection: ch_PP-OCRv4_det (4.7 MB) from deepghs/paddleocr
# - Recognition: en_PP-OCRv5_mobile_rec (7.8 MB) from monkt/paddleocr-onnx
# - Dictionary: PP-OCRv5 English (437 chars)
#
# Usage:
#   ./scripts/setup_ocr_models.sh              # Download to ./.models/
#   ./scripts/setup_ocr_models.sh /custom/path  # Download to custom path
#

set -e

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Directory to save models
MODELS_DIR="${1:-.models}"

echo "================================================================"
echo "  PDF Oxide OCR Models Setup"
echo "================================================================"
echo ""
echo "Download destination: $MODELS_DIR"
echo ""

# Create models directory
mkdir -p "$MODELS_DIR"

# Model sources, pinned to fixed revisions; every file is checked against
# its SHA-256 (the same pins as src/extractors/auto.rs).
MONKT_REV="7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65"
DEEPGHS_REV="e7bd63d9c674c96bd4fdab435af0efb383919c18"
PADDLEOCR_REV="dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf"

# Model URLs (V4 det + V5 rec - best English accuracy)
DET_URL="https://huggingface.co/deepghs/paddleocr/resolve/$DEEPGHS_REV/det/ch_PP-OCRv4_det/model.onnx"
REC_URL="https://huggingface.co/monkt/paddleocr-onnx/resolve/$MONKT_REV/languages/english/rec.onnx"
DICT_URL="https://huggingface.co/monkt/paddleocr-onnx/resolve/$MONKT_REV/languages/english/dict.txt"
DET_SHA256="30a86f5731181461d08021402766601e4302a9b9b9666be8aff402696339cdff"
REC_SHA256="4e16deb22c4da6468bdca539b2cd3c8687825538b67109177c47d359ab994cd7"
DICT_SHA256="e025a66d31f327ba0c232e03f407ae8d105e1e709e7ccb3f408aa778c24e70d6"

# Pinned SHA-256 of a language pack's file: sha256_for <lang> rec|dict
sha256_for() {
    case "$1:$2" in
        chinese:rec) echo "26fa4f47060f58e25962b9af6beaee05c8182b90e026c4ecc6db165d9dfdc38a" ;;
        chinese:dict) echo "d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b" ;;
        chinese_cht:rec) echo "e9c18904f7e982bd46bb984e1113d6b0361a20a3e5d87a9942ee1f90c9d846d3" ;;
        chinese_cht:dict) echo "832551fee1f2fbc97508772d81ebdc8dba12c00de97a35c71c9ddf43ddac1a83" ;;
        japan:rec) echo "37ab0d0c32a21c09d28682235da9dd6ce0af76699121203d2c5995cab5f12935" ;;
        japan:dict) echo "1dcfcb41eec90576a945b3084f22ade11ced506e24f14879245b071698f308e8" ;;
        korean:rec) echo "a24c96b1cace57c38fdbdea4c93f4571fbba4fdbc162867aee529b64a04cc18a" ;;
        korean:dict) echo "aa1fdc8ae8f7cd40a0ec4edb472eb0421e11427e6ccfee9915440742c18b0a20" ;;
        arabic:rec) echo "1be9c242e6f4cb974ba19e75b55368eee776c8fe411a7150616f82a210b974c0" ;;
        arabic:dict) echo "637c27c88512c22089bef927b34ada08f748dc132ac70facd68d8202384c2726" ;;
        cyrillic:rec) echo "befb0c18a5648d44c6e7891ea10d8ee8edd8ee98698e2b952c33474025273f31" ;;
        cyrillic:dict) echo "369a82c6c8c479784a5d726448b83b1eafb5fef0a4129a5eaa3929625ddcd132" ;;
        latin:rec) echo "f26feb219f30a5bf6cc8e8e69e5d05dae9114f10c657245747e5629edfacd0ad" ;;
        latin:dict) echo "8e6d4e3629788c35c31f7e530287d6147b549bb7a265bd6708bb281134429e2c" ;;
        devanagari:rec) echo "5a402cae34f84c7d252afbff5d9bbeae292365fc9f8408e862ee44a1e3298c69" ;;
        devanagari:dict) echo "b5f1be6d8bbff1a19fb96c5d4ca96a423380234bb7d2ce0e07b5838adb4d18ea" ;;
        ta:rec) echo "0efe02168a23dec719eb4fd21e0cec3db4cfa73b2a06453123946f184c956d38" ;;
        ta:dict) echo "e93e694814afd9ff1e918b6f4bb4267fb4c65a9344ee5d7464f9135b90c0a270" ;;
        te:rec) echo "974705f1c3e4c81c385b0885e1a453f0db7a903c0ae6bbac5f7b97cda30f711a" ;;
        te:dict) echo "ee9946a60d7701977474e89883694a4ca20eaa3868a23334bf7940dcd008f0f9" ;;
        ka:rec) echo "52a75cdf860878447a36b911299bf75419ad55b0e8e68f24904af507e19df958" ;;
        ka:dict) echo "fad3f765943275eec2134a6fbc9b52785426641104d4e7db3a159dc73f341dde" ;;
        *) echo "" ;;
    esac
}

# SHA-256 of a file, lowercase hex
file_sha256() {
    if command -v sha256sum &> /dev/null; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

# Model file paths
DET_PATH="$MODELS_DIR/det.onnx"
REC_PATH="$MODELS_DIR/rec.onnx"
DICT_PATH="$MODELS_DIR/en_dict.txt"

# Function to download file with progress
download_file() {
    local url=$1
    local output=$2
    local name=$3
    local sha256=$4

    if [ -z "$sha256" ]; then
        echo -e "${RED}ERROR: no pinned SHA-256 for $name${NC}"
        return 1
    fi
    if [ -f "$output" ] && [ "$(file_sha256 "$output")" = "$sha256" ]; then
        echo -e "${GREEN}OK${NC} $name already exists"
        return 0
    fi

    echo -e "${YELLOW}Downloading $name...${NC}"

    if command -v curl &> /dev/null; then
        # -f makes curl exit non-zero on an HTTP error so an error body is never
        # saved as a model file; --retry* rides out transient Hugging Face
        # 429/5xx/timeouts. Without these, a hiccup wrote the error page into
        # det.onnx/rec.onnx, the step "succeeded", and ort later failed to load
        # the bogus model so OCR silently fell back to empty text.
        # No --retry-delay: curl then waits as long as the server's Retry-After
        # says, or twice as long each time. A fixed three seconds asked a server
        # answering "too many requests" five more times in a quarter of a minute.
        curl -fL --retry 8 --retry-all-errors --max-time 600 \
            --progress-bar "$url" -o "$output" || {
            echo -e "${RED}ERROR: download failed for $name${NC}"
            rm -f "$output"
            return 1
        }
    elif command -v wget &> /dev/null; then
        wget --tries=5 --retry-connrefused --timeout=120 --show-progress -q "$url" -O "$output" || {
            echo -e "${RED}ERROR: download failed for $name${NC}"
            rm -f "$output"
            return 1
        }
    else
        echo -e "${RED}ERROR: Neither curl nor wget found.${NC}"
        return 1
    fi

    if [ ! -s "$output" ]; then
        echo -e "${RED}ERROR: $name is empty${NC}"
        rm -f "$output"
        return 1
    fi

    # Integrity guard: reject an error page (HTML/JSON) or a truncated body that
    # slipped through with a 200 status — otherwise it masquerades as a model and
    # only surfaces as a silent OCR fallback at runtime.
    case "$output" in
        *.onnx)
            local head_byte
            head_byte=$(head -c 1 "$output")
            if [ "$head_byte" = "<" ] || [ "$head_byte" = "{" ]; then
                echo -e "${RED}ERROR: $name is not a valid ONNX model (got an error page)${NC}"
                rm -f "$output"
                return 1
            fi
            local bytes
            bytes=$(wc -c < "$output")
            if [ "$bytes" -lt 100000 ]; then
                echo -e "${RED}ERROR: $name is implausibly small ($bytes bytes) — truncated download${NC}"
                rm -f "$output"
                return 1
            fi
            ;;
    esac

    if [ "$(file_sha256 "$output")" != "$sha256" ]; then
        echo -e "${RED}ERROR: $name does not match its pinned SHA-256${NC}"
        rm -f "$output"
        return 1
    fi

    local size
    size=$(du -h "$output" | cut -f1)
    echo -e "${GREEN}OK${NC} Downloaded $name ($size)"
    return 0
}

# Download models
echo "================================================================"
echo "Downloading models (V4 detection + V5 recognition)"
echo "================================================================"
echo ""
echo "Model Information:"
echo "   Detection:   ch_PP-OCRv4_det (~4.7 MB)"
echo "   Recognition: en_PP-OCRv5_mobile_rec (~7.8 MB)"
echo "   Dictionary:  PP-OCRv5 English (437 chars incl. space)"
echo ""

download_file "$DET_URL" "$DET_PATH" "Detection model (PP-OCRv4)" "$DET_SHA256"
download_file "$REC_URL" "$REC_PATH" "Recognition model (PP-OCRv5)" "$REC_SHA256"
# Kept as served so it matches its hash; the recognizer adds PaddleOCR's
# trailing space class itself.
download_file "$DICT_URL" "$DICT_PATH" "Dictionary (PP-OCRv5 English)" "$DICT_SHA256"

# ---------------------------------------------------------------------
# Optional per-language recognition models (multi-language OCR, an earlier report).
# Usage: setup_ocr_models.sh <dir> <lang>...   e.g. ... chinese arabic
# Saved as rec_<lang>.onnx / <lang>_dict.txt so AutoExtractor's
# language-aware loader (ocr_languages) can select them. The detector
# (det.onnx, above) is shared and script-agnostic. Availability is
# upstream-bound: chinese/arabic/korean/latin/cyrillic/devanagari/
# ka/ta/te/japan/chinese_cht all have deepghs PP-OCRv3 (or monkt
# PP-OCRv5) ONNX rec models and are downloaded below. Only hebrew has
# NO upstream ONNX rec model (provisioning limit, not our code).
shift || true
# Per-language recognition models: deepghs/paddleocr (same provenance
# as the detector above) has PP-OCRv3 ONNX rec models for a broad set
# — cyrillic, arabic, latin, devanagari, korean, japan, chinese_cht,
# ka, ta, te. Dictionaries come from PaddleOCR upstream. Saved as
# rec_<lang>.onnx / <lang>_dict.txt for the language-aware loader.
REC_BASE="https://huggingface.co/deepghs/paddleocr/resolve/$DEEPGHS_REV/rec"
DICT_BASE="https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/$PADDLEOCR_REV/ppocr/utils/dict"
for lang in "$@"; do
    case "$lang" in
        en|eng|english) continue ;;  # default rec.onnx/en_dict.txt
        ru|rus|russian) lang=cyrillic ;;
        zh|ch|chi) lang=chinese ;;
    esac
    echo ""
    echo -e "${YELLOW}Fetching language pack: $lang${NC}"
    rp="$MODELS_DIR/rec_${lang}.onnx"
    dp="$MODELS_DIR/${lang}_dict.txt"
    if [ "$lang" = "chinese" ]; then
        # Chinese uses the v5 mobile rec + ppocr keys (large dict).
        ru_ok=0
        download_file "https://huggingface.co/monkt/paddleocr-onnx/resolve/$MONKT_REV/languages/chinese/rec.onnx" "$rp" "rec (chinese)" "$(sha256_for chinese rec)" \
          && download_file "https://huggingface.co/monkt/paddleocr-onnx/resolve/$MONKT_REV/languages/chinese/dict.txt" "$dp" "dict (chinese)" "$(sha256_for chinese dict)" && ru_ok=1
    else
        ru_ok=0
        download_file "$REC_BASE/${lang}_PP-OCRv3_rec/model.onnx" "$rp" "rec ($lang)" "$(sha256_for "$lang" rec)" \
          && download_file "$DICT_BASE/${lang}_dict.txt" "$dp" "dict ($lang)" "$(sha256_for "$lang" dict)" && ru_ok=1
    fi
    if [ "$ru_ok" = "1" ]; then
        echo -e "${GREEN}OK${NC} language pack '$lang' ready (rec_${lang}.onnx / ${lang}_dict.txt)"
    else
        rm -f "$rp" "$dp"
        echo -e "${RED}NOTE${NC} '$lang' has no PaddleOCR ONNX rec model upstream — skipped"
        echo -e "       (e.g. Hebrew: dict exists but no published rec model;"
        echo -e "        the loader is ready the instant a pair is provided.)"
    fi
done

echo ""
echo "================================================================"
echo "Setup Complete!"
echo "================================================================"
echo ""
echo -e "${GREEN}Model files ready:${NC}"
echo "   Detection:   $DET_PATH"
echo "   Recognition: $REC_PATH"
echo "   Dictionary:  $DICT_PATH"
echo ""
echo "Usage (Rust):"
echo "   use pdf_oxide::ocr::{OcrEngine, OcrConfig};"
echo ""
echo "   let engine = OcrEngine::new("
echo "       \"$DET_PATH\","
echo "       \"$REC_PATH\","
echo "       \"$DICT_PATH\","
echo "       OcrConfig::default(),"
echo "   )?;"
echo ""
echo "Usage (Python):"
echo "   from pdf_oxide import OcrEngine, OcrConfig"
echo ""
echo "   engine = OcrEngine("
echo "       det_model_path=\"$DET_PATH\","
echo "       rec_model_path=\"$REC_PATH\","
echo "       dict_path=\"$DICT_PATH\","
echo "   )"
echo ""
echo "Note: ONNX Runtime (v1.23+) must be available at runtime."
echo "  Set LD_LIBRARY_PATH or install the system package."
echo ""
