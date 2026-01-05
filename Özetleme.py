import tkinter as tk
from tkinter import filedialog, messagebox
import re
import pickle
import threading

import pdfplumber
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer, util

import ttkbootstrap as tb
from ttkbootstrap.constants import *


MODEL_KLASORU = "./benim_mt5_modelim"
EMB_PATH = "benzerlik_embeddings.pkl"


def pdf_to_text(pdf_path):
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
    return re.sub(r"\n+", "\n", text).strip()

def extract_abstract(text):
    low = text.lower()
    for k in ["özet", "abstract"]:
        if k in low:
            i = low.index(k)
            return text[i:i+2000]
    return ""

def extract_conclusion(text):
    low = text.lower()
    for k in ["sonuç", "conclusion", "discussion", "tartışma"]:
        if k in low:
            i = low.index(k)
            return text[i:i+2500]
    return ""


class AcademicApp(tb.Window):
    def __init__(self):
        super().__init__(themename="darkly")
        self.title("🎓 Akademik Makale Analiz ve Türkçe Özetleme Sistemi")
        self.geometry("1700x900")
        self.minsize(1400, 800)

        self.tokenizer = None
        self.model = None
        self.embed_model = None
        self.db = None

        self._build_ui()
        self._load_models_async()

    def _build_ui(self):
        self.columnconfigure(1, weight=1)
        self.rowconfigure(1, weight=1)


        header = tb.Frame(self, padding=15)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")

        tb.Label(
            header,
            text="Akademik Makale Analiz ve Türkçe Uzun Özetleme Sistemi",
            font=("Segoe UI", 22, "bold")
        ).pack(anchor="w")

        tb.Label(
            header,
            text="PDF → Türkçe Akademik Özet + Benzer Makale Önerisi (Cosine Similarity)",
            bootstyle="secondary"
        ).pack(anchor="w", pady=(5, 0))


        left = tb.Frame(self, padding=15)
        left.grid(row=1, column=0, sticky="ns")

        tb.Button(
            left,
            text="📂 PDF Yükle",
            bootstyle="success",
            command=self.select_pdf,
            width=30
        ).pack(pady=5)

        tb.Button(
            left,
            text="🧹 Temizle",
            bootstyle="secondary",
            command=self.clear_all,
            width=30
        ).pack(pady=5)

        tb.Separator(left).pack(fill="x", pady=15)


        tb.Label(left, text="Özet Ayarları", font=("Segoe UI", 12, "bold")).pack(anchor="w")

        self.var_beam = tk.IntVar(value=7)
        self.var_min = tk.IntVar(value=200)
        self.var_max = tk.IntVar(value=700)

        self._spin(left, "Beam:", self.var_beam, 1, 12)
        self._spin(left, "Min Uzunluk:", self.var_min, 50, 600)
        self._spin(left, "Max Uzunluk:", self.var_max, 200, 1200)

        self.var_gpu = tk.BooleanVar(value=torch.cuda.is_available())
        tb.Checkbutton(
            left,
            text="GPU kullan (varsa)",
            variable=self.var_gpu,
            bootstyle="round-toggle"
        ).pack(anchor="w", pady=10)


        main = tb.Frame(self, padding=10)
        main.grid(row=1, column=1, sticky="nsew")
        main.columnconfigure((0,1,2), weight=1)
        main.rowconfigure(0, weight=1)

        self.txt_full = self._text_panel(main, 0, "📄 Makale Metni")
        self.txt_sum  = self._text_panel(main, 1, "✍️ TÜRKÇE Akademik Uzun Özet")
        self.txt_sim  = self._text_panel(main, 2, "🔍 Benzer Makale Önerileri")

        footer = tb.Frame(self, padding=10)
        footer.grid(row=2, column=0, columnspan=2, sticky="ew")
        footer.columnconfigure(0, weight=1)

        self.status = tb.Label(footer, text="Hazır", bootstyle="secondary")
        self.status.grid(row=0, column=0, sticky="w")

        self.pbar = tb.Progressbar(footer, mode="indeterminate", length=250)
        self.pbar.grid(row=0, column=1, sticky="e")

    def _spin(self, parent, label, var, f, t):
        row = tb.Frame(parent)
        row.pack(fill="x", pady=4)
        tb.Label(row, text=label).pack(side="left")
        tb.Spinbox(row, from_=f, to=t, textvariable=var, width=8).pack(side="right")

    def _text_panel(self, parent, col, title):
        box = tb.Labelframe(parent, text=title, padding=8)
        box.grid(row=0, column=col, sticky="nsew", padx=5)
        box.rowconfigure(0, weight=1)
        box.columnconfigure(0, weight=1)

        txt = tk.Text(
            box,
            wrap="word",
            bg="#0b1220",
            fg="white",
            font=("Consolas", 10),
            insertbackground="white"
        )
        txt.grid(row=0, column=0, sticky="nsew")

        sb = tb.Scrollbar(box, orient="vertical", command=txt.yview)
        sb.grid(row=0, column=1, sticky="ns")
        txt.configure(yscrollcommand=sb.set)

        return txt

    def _load_models_async(self):
        self._busy(True, "Modeller yükleniyor...")
        def job():
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_KLASORU)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_KLASORU)
            self.embed_model = SentenceTransformer(
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            )
            with open(EMB_PATH, "rb") as f:
                self.db = pickle.load(f)

            self._busy(False, "Hazır. PDF seçebilirsin.")
        threading.Thread(target=job, daemon=True).start()

    def select_pdf(self):
        path = filedialog.askopenfilename(filetypes=[("PDF", "*.pdf")])
        if not path:
            return

        self.clear_all()
        self._busy(True, "PDF okunuyor...")

        def job():
            full = pdf_to_text(path)
            self.txt_full.insert("end", full[:25000])

            self._busy(True, "Türkçe özet çıkarılıyor...")
            content = extract_abstract(full) + extract_conclusion(full) + full[:6000]
            summary = self.summarize_tr(content)
            self.txt_sum.insert("end", summary)

            self._busy(True, "Benzerlik hesaplanıyor...")
            sims = self.find_similar(summary)
            self.txt_sim.insert("end", "📌 En Benzer 3 Makale:\n\n")
            for i,(s,txt) in enumerate(sims,1):
                self.txt_sim.insert("end", f"{i}. Skor: {s:.3f}\n{txt[:600]}...\n\n")

            self._busy(False, "İşlem tamamlandı.")
        threading.Thread(target=job, daemon=True).start()

    def summarize_tr(self, text):
        prompt = (
            "Aşağıdaki akademik metni TÜRKÇE olarak, "
            "bilimsel ve akademik bir üslupla, "
            "uzun ve ayrıntılı şekilde özetle:\n\n"
            + text
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=768
        )

        if torch.cuda.is_available() and self.var_gpu.get():
            self.model.to("cuda")
            inputs = {k:v.to("cuda") for k,v in inputs.items()}
        else:
            self.model.to("cpu")

        out = self.model.generate(
            **inputs,
            min_length=self.var_min.get(),
            max_length=self.var_max.get(),
            num_beams=self.var_beam.get(),
            no_repeat_ngram_size=3,
            length_penalty=1.3
        )
        return self.tokenizer.decode(out[0], skip_special_tokens=True)

    def find_similar(self, text):
        q = self.embed_model.encode(text, convert_to_tensor=True)
        scores = util.cos_sim(q, self.db["embeddings"])[0]
        top = torch.topk(scores, 3)
        return [(float(s), self.db["summaries"][int(i)]) for i,s in zip(top.indices, top.values)]

    def clear_all(self):
        for t in [self.txt_full, self.txt_sum, self.txt_sim]:
            t.delete("1.0", "end")

    def _busy(self, state, msg):
        self.status.config(text=msg)
        if state:
            self.pbar.start(12)
        else:
            self.pbar.stop()
        self.update_idletasks()


if __name__ == "__main__":
    app = AcademicApp()
    app.mainloop()
