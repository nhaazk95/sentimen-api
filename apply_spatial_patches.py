#!/usr/bin/env python3
"""apply_spatial_patches.py

Terapkan 6 patch untuk menambahkan INSIGHT SPASIAL (HEXAGON)
ke agen gpt-oss-120b di ops_agent.py.

Cara pakai (dari root project, sejajar ops_agent.py):
    python apply_spatial_patches.py

Script akan:
  1. Cek SEMUA anchor (teks unik) ditemukan — kalau ada yang hilang,
     script berhenti tanpa menyentuh file sama sekali.
  2. Backup ops_agent.py -> ops_agent.py.bak
  3. Terapkan semua patch
  4. Tulis ulang ops_agent.py
  5. Cetak laporan verifikasi

Patch yang diterapkan:
  P1  : run_agentic_routine — pre-compute spaSial + injeksi konteks ke prompt
  P2a : AGENT_TOOLS_SCHEMA — tambah property insight_spasial
  P2b : AGENT_TOOLS_SCHEMA — tambah insight_spasial ke required
  P3a : kirim_email_negatif — terima parameter insight_spasial
  P3b : kirim_email_negatif — teruskan insight_spasial ke _susun_email
  P4a : _susun_email — signature + parameter insight_spasial
  P4b : _susun_email — render plain-text INSIGHT SPASIAL
  P4c : _susun_email — definisi variabel spatial_html
  P4d : _susun_email — inject spatial_html ke email HTML
  P5a : helper _safe_json_for_llm (JSON-safe truncation)
  P5b : ganti [:2000] truncation di kedua agentic routine
  P6  : SYSTEM_PROMPT — tambah ATURAN INSIGHT SPASIAL
"""
import os
import shutil
import sys

SRC = "ops_agent.py"
BAK = "ops_agent.py.bak"

PATCHES = [
    # ============================================================
    # P6: SYSTEM_PROMPT — tambah ATURAN INSIGHT SPASIAL
    # ============================================================
    ("P6: SYSTEM_PROMPT spatial rules",
     'Kamu WAJIB mengisi `detail_rs` berupa array/list objek untuk MASING-MASING nama RS yang memiliki ulasan negatif.\n"""',
     '''Kamu WAJIB mengisi `detail_rs` berupa array/list objek untuk MASING-MASING nama RS yang memiliki ulasan negatif.

ATURAN INSIGHT SPASIAL (WAJIB DIPATUHI):
1. Saat memanggil `kirim_email_agentic`, kamu WAJIB mengisi field `insight_spasial`.
2. `insight_spasial` = 1-3 kalimat yang WAJIB menyebut:
   - Nama sel hexagon atau koordinat lokasi (dari KONTEKS SPASIAL atau hasil `analisis_spasial_hexagon`)
   - % negatif dan jumlah ulasan di sel itu
   - Nama RS yang ada di dalam sel tersebut
   - Topik keluhan dominan di sel
3. JIKA ada 2+ RS di sel yang sama dengan keluhan serupa -> sebut "indikasi masalah sistemik area".
4. JIKA tidak ada hotspot -> tulis: "Tidak ditemukan klaster spasial signifikan pada periode ini."
5. DILARANG mengarang data spasial. Sumber kebenaran hanya:
   - Blok "KONTEKS SPASIAL" di pesan user, ATAU
   - Output tool `analisis_spasial_hexagon`.
"""''',
     False),

    # ============================================================
    # P2a: AGENT_TOOLS_SCHEMA — add insight_spasial property
    # ============================================================
    ("P2a: schema insight_spasial property",
     '''                                "rekomendasi": {"type": "string", "description": "1 kalimat rekomendasi tindakan operasional khusus RS ini."}
                            },
                            "required": ["rs", "ringkasan", "rekomendasi"]
                        }
                    }
                },''',
     '''                                "rekomendasi": {"type": "string", "description": "1 kalimat rekomendasi tindakan operasional khusus RS ini."}
                            },
                            "required": ["rs", "ringkasan", "rekomendasi"]
                        }
                    },
                    "insight_spasial": {
                        "type": "string",
                        "description": "1-3 kalimat insight spasial BERBASIS data hexagon yang kamu terima. Sebut sel/koordinat, % negatif, nama RS di dalam sel, dan topik dominan. Jika tidak ada hotspot, tulis 'Tidak ditemukan klaster spasial signifikan.' Jangan mengarang."
                    }
                },''',
     False),

    # ============================================================
    # P2b: AGENT_TOOLS_SCHEMA — add insight_spasial to required
    # ============================================================
    ("P2b: schema required insight_spasial",
     '''                "required": ["urgensi", "detail_rs"]
            }
        }
    }
]

# ------------------------------------------------------------------ TOOLS SCHEMA LAPORAN BULANAN''',
     '''                "required": ["urgensi", "detail_rs", "insight_spasial"]
            }
        }
    }
]

# ------------------------------------------------------------------ TOOLS SCHEMA LAPORAN BULANAN''',
     False),

    # ============================================================
    # P5a: helper _safe_json_for_llm
    # ============================================================
    ("P5a: _safe_json_for_llm helper",
     '''_LOCK = asyncio.Lock()


def ops_running():''',
     '''def _safe_json_for_llm(obj, max_chars=6000):
    """JSON-safe truncation: pangkas list/string, JANGAN potong di tengah JSON."""
    s = json.dumps(obj, ensure_ascii=False)
    if len(s) <= max_chars:
        return s
    if isinstance(obj, dict):
        obj = dict(obj)
        for k in list(obj.keys()):
            v = obj[k]
            if isinstance(v, list) and len(v) > 5:
                obj[k] = v[:5]
            elif isinstance(v, str) and len(v) > 800:
                obj[k] = v[:800] + " ...(dipotong)"
        s2 = json.dumps(obj, ensure_ascii=False)
        if len(s2) > max_chars:
            biggest = max(obj.keys(), key=lambda x: len(json.dumps(obj[x], ensure_ascii=False)))
            obj[biggest] = "(dipotong karena terlalu besar; panggil tool dengan parameter lebih sempit)"
            s2 = json.dumps(obj, ensure_ascii=False)
        return s2
    return s[:max_chars]


_LOCK = asyncio.Lock()


def ops_running():''',
     False),

    # ============================================================
    # P5b: ganti [:2000] -> _safe_json_for_llm(res, 6000) di SEMUA tempat
    # ============================================================
    ("P5b: safe json truncation (multi)",
     '''"content": json.dumps(res, ensure_ascii=False)[:2000]''',
     '''"content": _safe_json_for_llm(res, 6000)''',
     True),

    # ============================================================
    # P1: pre-compute spatial di run_agentic_routine
    # ============================================================
    ("P1: pre-compute spatial in run_agentic_routine",
     '''        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Jalankan rutinitas pemantauan ulasan sekarang. "
                                        "Setelah ambil dan cek negatif, panggil juga "
                                        "analisis_spasial_hexagon mode=hotspots "
                                        "untuk insight spasial."}
        ]''',
     '''        # ---- WAJIB: pre-compute spasial hexagon (tidak bergantung LLM) ----
        _spatial_ctx = "(belum ada data spasial)"
        try:
            _sp = tools.analisis_spasial_hexagon(mode="hotspots", days=7, top_n=5)
            if _sp.get("jumlah_hotspot", 0) > 0:
                _L = [f"ANALISIS SPASIAL HEXAGON (7 hari terakhir, hex "
                      f"{_sp.get('hex_size_km')} km, engine {_sp.get('engine')}):"]
                _L.append(f"Total hotspot: {_sp['jumlah_hotspot']}")
                for _i, _h in enumerate(_sp["hotspot"][:5], 1):
                    _rs = ", ".join(f"{x['rs']}({x['n']})" for x in _h["rs_list"][:3])
                    _tp = ", ".join(f"{t['topik']}({t['count']}x)"
                                    for t in _h["top_complaints"][:3])
                    _L.append(
                        f"  #{_i} Sel {_h['cell']} @ ({_h['center']['lat']}, "
                        f"{_h['center']['lon']}): {_h['total']} ulasan | "
                        f"{_h['negatif_pct']}% negatif | rating {_h['avg_rating']} | "
                        f"RS: {_rs or '-'} | topik: {_tp or '-'}"
                    )
                _spatial_ctx = "\\n".join(_L)
            else:
                _spatial_ctx = ("ANALISIS SPASIAL: tidak ditemukan hotspot signifikan "
                                "(threshold: >=3 negatif & >=40% negatif) dalam 7 hari terakhir.")
        except Exception as _e:
            _spatial_ctx = f"(analisis spasial gagal: {_e})"
            print(f"[AGENTIC DEBUG] Pre-spatial gagal: {_e}", flush=True)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content":
                "Jalankan rutinitas pemantauan ulasan sekarang.\\n\\n"
                "== KONTEKS SPASIAL (SUDAH DIHITUNG, WAJIB DIPAKAI) ==\\n"
                f"{_spatial_ctx}\\n"
                "== AKHIR KONTEKS SPASIAL ==\\n\\n"
                "Setelah ambil & cek negatif, saat memanggil `kirim_email_agentic` "
                "kamu WAJIB mengisi field `insight_spasial` dengan 1-3 kalimat yang "
                "menyebut sel/koordinat, % negatif, RS di dalam sel, dan topik dominan. "
                "Jika tidak ada hotspot, tulis: 'Tidak ditemukan klaster spasial signifikan.'"}
        ]''',
     False),

    # ============================================================
    # P3a: kirim_email_negatif signature
    # ============================================================
    ("P3a: kirim_email_negatif signature",
     '''    def kirim_email_negatif(self, ringkasan="", urgensi="RENDAH", rekomendasi="", detail_rs=None):''',
     '''    def kirim_email_negatif(self, ringkasan="", urgensi="RENDAH", rekomendasi="", detail_rs=None, insight_spasial=""):''',
     False),

    # ============================================================
    # P3b: pass insight_spasial to _susun_email
    # ============================================================
    ("P3b: pass insight_spasial to _susun_email",
     '''        subject, body, html = _susun_email(
            rows, ringkasan=ringkasan, urgensi=urgensi,
            rekomendasi=rekomendasi, detail_rs=detail_rs
        )''',
     '''        subject, body, html = _susun_email(
            rows, ringkasan=ringkasan, urgensi=urgensi,
            rekomendasi=rekomendasi, detail_rs=detail_rs,
            insight_spasial=insight_spasial
        )''',
     False),

    # ============================================================
    # P4a: _susun_email signature
    # ============================================================
    ("P4a: _susun_email signature",
     '''def _susun_email(rows, ringkasan="", urgensi="RENDAH", rekomendasi="", detail_rs=None):''',
     '''def _susun_email(rows, ringkasan="", urgensi="RENDAH", rekomendasi="", detail_rs=None, insight_spasial=""):''',
     False),

    # ============================================================
    # P4b: plain text insight_spasial
    # ============================================================
    ("P4b: _susun_email plain text insight_spasial",
     '''    t = [f"ULASAN NEGATIF BARU ({urgensi})", waktu, f"{n} ulasan negatif di {k} rumah sakit", ""]''',
     '''    t = [f"ULASAN NEGATIF BARU ({urgensi})", waktu, f"{n} ulasan negatif di {k} rumah sakit", ""]
    if (insight_spasial or "").strip():
        t.append("== INSIGHT SPASIAL (HEXAGON) ==")
        t.append(insight_spasial)
        t.append("")''',
     False),

    # ============================================================
    # P4c: define spatial_html variable (sebelum html = (...))
    # ============================================================
    ("P4c: define spatial_html",
     '''            f'<tr><td style="padding:2px 28px 0 28px;">{"".join(kartu(r) for r in items)}</td></tr>')

    html = (''',
     '''            f'<tr><td style="padding:2px 28px 0 28px;">{"".join(kartu(r) for r in items)}</td></tr>')

    spatial_html = ""
    if (insight_spasial or "").strip():
        spatial_html = (
            '<tr><td style="padding:18px 28px 0 28px;font-family:Arial,Helvetica,sans-serif;">'
            '<div style="background:#ecfdf5;border-left:4px solid #059669;'
            'border-radius:6px;padding:12px 14px;margin-top:8px;">'
            '<div style="font-size:11px;font-weight:700;color:#047857;letter-spacing:.5px;">'
            '\\U0001F5FA\\uFE0F INSIGHT SPASIAL (HEXAGON)</div>'
            '<div style="font-size:13px;line-height:1.55;color:#064e3b;margin-top:6px;">'
            + esc(insight_spasial).replace("\\n", "<br>") +
            '</div></div></td></tr>'
        )

    html = (''',
     False),

    # ============================================================
    # P4d: inject spatial_html into email
    # ============================================================
    ("P4d: inject spatial_html into email",
     '''        f'<span style="font-size:14px;color:#374151;"> ulasan negatif di {k} rumah sakit</span></td></tr>'
        + "".join(bagian) +''',
     '''        f'<span style="font-size:14px;color:#374151;"> ulasan negatif di {k} rumah sakit</span></td></tr>'
        + spatial_html
        + "".join(bagian) +''',
     False),
]


def apply():
    if not os.path.exists(SRC):
        print(f"[FATAL] {SRC} tidak ditemukan di {os.getcwd()}")
        sys.exit(1)

    with open(SRC, "r", encoding="utf-8") as f:
        text = f.read()

    orig_len = len(text)
    applied = []
    failed = []

    for name, old, new, multi in PATCHES:
        count = text.count(old)
        if count == 0:
            failed.append((name, "anchor TIDAK ditemukan"))
            print(f"[FAIL] {name}: anchor tidak ditemukan")
            continue
        if not multi and count > 1:
            print(f"[WARN] {name}: anchor muncul {count}x (harapnya 1x); replace 1x saja")
            text = text.replace(old, new, 1)
            applied.append(name)
            continue
        text = text.replace(old, new) if multi else text.replace(old, new, 1)
        applied.append(name)
        print(f"[OK]   {name} (replaced {count if multi else 1}x)")

    if failed:
        print("\n=== ADA PATCH GAGAL ===")
        for name, why in failed:
            print(f"  - {name}: {why}")
        print("File TIDAK diubah. Cocokkan anchor di file Anda, lalu edit manual.")
        sys.exit(1)

    shutil.copy2(SRC, BAK)
    with open(SRC, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"\n=== SELESAI ===")
    print(f"  {len(applied)}/{len(PATCHES)} patch diterapkan")
    print(f"  Backup: {BAK}")
    print(f"  Baru:   {SRC} ({orig_len} -> {len(text)} bytes, +{len(text) - orig_len})")
    print(f"\nVerifikasi cepat:")
    print(f"  grep -n 'insight_spasial' ops_agent.py | wc -l  "
          f"→ harap >= 12")
    print(f"  grep -n '_safe_json_for_llm' ops_agent.py       "
          f"→ harap >= 3")


if __name__ == "__main__":
    apply()