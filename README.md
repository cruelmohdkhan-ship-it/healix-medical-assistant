# HEALIX 🩺 — AI Medical Assistant (Hackathon Edition)

**Owner:** Nadeem Khan  
**Team:** Healixians  
**Tech Stack:** Streamlit + PaddleOCR + Ollama (local LLM + optional vision model)  
**Modes:** Pharmacist (Prescription Decoder) + Radiologist (X-ray Assistant) + Virtual Nurse Chat

HEALIX is a lightweight, offline-friendly medical assistant built for hackathons and real-world demos. It can:
- **Decode prescriptions from photos** (OCR → structured medicines + timing + safety notes)
- **Assist with X-ray interpretation** using a local **vision-capable model** (Ollama) when available
- Provide **short, professional nurse-style chat** based on the extracted context
- Generate a **calendar (.ics)** to help users follow medicine schedules

---

## ✨ Key Features

### 1) Pharmacist Mode — Prescription Decoder
- Upload a prescription image (jpg/png/jpeg)
- HEALIX extracts text using **PaddleOCR** and converts it into structured JSON:
  - diagnosis (if present)
  - medicine names + dosage + timing + duration
  - diet suggestions and allergy warnings
- One-click **“Add to Calendar”** to create an ICS schedule file

> The OCR engine is designed to work across PaddleOCR versions (2.x & 3.x). :contentReference[oaicite:0]{index=0}

### 2) Radiologist Mode — X-ray Assistant
- Upload an X-ray image
- Uses **Ollama vision model** (e.g., `llava:7b`) to generate:
  - likely findings (cautious language if uncertain)
  - immediate precautions (RICE, immobilization, red flags)
  - diet support for bone healing (protein, calcium, vitamin D, vitamin C)
  - allergy cautions relevant to injury care

> Radiologist mode uses a **vision-capable model** rather than OCR because X-rays typically contain no usable text. :contentReference[oaicite:1]{index=1}

### 3) Dr. HEALIX — Virtual Nurse Chat
A chat assistant that is:
- **Concise** (6–8 lines max)
- Bullet-point based
- Non-vague and non-repetitive
- Only escalates to “see a doctor” with **clear red flags**

> Nurse-style system prompt is enforced in the chat pipeline. :contentReference[oaicite:2]{index=2}

### 4) Family Hub (Profiles)
A simple UI selector for different family members to simulate multiple users (hackathon-friendly UX). :contentReference[oaicite:3]{index=3}

### 5) Safe Developer Tools (Locked)
A Settings section contains internal testing toggles and debug mode, protected behind a **Developer unlock** password field. :contentReference[oaicite:4]{index=4}

---

## 🧠 How It Works (Pipeline)

### Pharmacist Pipeline
1. Upload prescription image
2. OCR extracts text (PaddleOCR)
3. Ollama text model converts OCR text → **strict JSON**
4. UI renders medicines + diet/allergy + calendar schedule

Relevant code: `run_analysis()` + OCR helper functions. :contentReference[oaicite:5]{index=5}

### Radiology Pipeline
1. Upload X-ray image
2. Image is converted to base64 PNG
3. Ollama **vision model** analyzes image → **strict JSON**
4. UI renders findings + recommendations + diet/allergy notes

Relevant code: `_analyze_xray_with_vision()` + `_xray_system_prompt_from_image()`. :contentReference[oaicite:6]{index=6}

---

## 🗂️ Project Structure


