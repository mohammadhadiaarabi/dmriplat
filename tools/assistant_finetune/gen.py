"""Training data for a dmriplat assistant model: user requests -> dmriplat tool calls (or a reply).

Generated from templates with varied study contexts (scan id styles, participant columns,
bundles), in English (French and Persian templates exist: LANG_WEIGHTS). Two disjoint template pools: 'train' and 'test'
(the test requests are worded differently from anything seen in training)."""
import json, random

BUNDLES = {  # name: (English phrases, French, Persian)
    "AF_left": (["left arcuate fasciculus", "left arcuate", "left AF", "arcuate on the left"], ["faisceau arqué gauche"], ["فاسیکولوس قوسی چپ"]),
    "AF_right": (["right arcuate fasciculus", "right arcuate", "right AF"], ["faisceau arqué droit"], ["فاسیکولوس قوسی راست"]),
    "CST_left": (["left corticospinal tract", "left CST", "left pyramidal tract"], ["faisceau corticospinal gauche"], ["راه قشری‌نخاعی چپ"]),
    "CST_right": (["right corticospinal tract", "right CST", "right pyramidal tract"], ["faisceau corticospinal droit"], ["راه قشری‌نخاعی راست"]),
    "UF_left": (["left uncinate fasciculus", "left uncinate", "left UF"], ["faisceau unciné gauche"], ["فاسیکولوس قلابی چپ"]),
    "UF_right": (["right uncinate fasciculus", "right uncinate", "right UF"], ["faisceau unciné droit"], ["فاسیکولوس قلابی راست"]),
    "IFO_left": (["left inferior fronto-occipital fasciculus", "left IFOF"], ["FFOI gauche"], ["فاسیکولوس پیشانی‌پس‌سری تحتانی چپ"]),
    "IFO_right": (["right inferior fronto-occipital fasciculus", "right IFOF"], ["FFOI droit"], ["فاسیکولوس پیشانی‌پس‌سری تحتانی راست"]),
    "ILF_left": (["left inferior longitudinal fasciculus", "left ILF"], ["faisceau longitudinal inférieur gauche"], ["فاسیکولوس طولی تحتانی چپ"]),
    "ILF_right": (["right inferior longitudinal fasciculus", "right ILF"], ["faisceau longitudinal inférieur droit"], ["فاسیکولوس طولی تحتانی راست"]),
    "CC": (["corpus callosum", "CC"], ["corps calleux"], ["جسم پینه‌ای"]),
    "CG_left": (["left cingulum", "left CG"], ["cingulum gauche"], ["سینگولوم چپ"]),
    "CG_right": (["right cingulum", "right CG"], ["cingulum droit"], ["سینگولوم راست"]),
    "SLF_I_left": (["left SLF I", "left superior longitudinal fasciculus I"], ["FLS I gauche"], ["فاسیکولوس طولی فوقانی I چپ"]),
    "OR_left": (["left optic radiation", "left OR"], ["radiations optiques gauches"], ["تشعشع بینایی چپ"]),
    "OR_right": (["right optic radiation", "right OR"], ["radiations optiques droites"], ["تشعشع بینایی راست"]),
}
PAIRS = {"arcuate": "AF", "uncinate": "UF", "corticospinal tract": "CST", "cingulum": "CG", "optic radiation": "OR",
         "inferior longitudinal fasciculus": "ILF", "inferior fronto-occipital fasciculus": "IFO"}
PAIRS_FR = {"faisceau arqué": "AF", "faisceau unciné": "UF", "faisceau corticospinal": "CST", "cingulum": "CG",
            "faisceau longitudinal inférieur": "ILF"}
PAIRS_FA = {"فاسیکولوس قوسی": "AF", "فاسیکولوس قلابی": "UF", "راه قشری‌نخاعی": "CST"}
MEASURES = {"FA": ["FA", "fractional anisotropy"], "MD": ["MD", "mean diffusivity"], "RD": ["RD", "radial diffusivity"],
            "AD": ["AD", "axial diffusivity"], "NODDI_NDI": ["NDI", "neurite density", "NODDI NDI"],
            "NODDI_ODI": ["ODI", "orientation dispersion", "NODDI ODI"], "FW": ["free water", "FW"]}
TERMS = ["FA", "MD", "RD", "AD", "NODDI", "DKI", "free water", "tractography", "b-value", "eddy current", "susceptibility distortion",
         "tract profile", "connectome", "CSD", "DTI", "SNR", "head motion", "b0", "MNI space", "fiber orientation distribution",
         "kurtosis", "streamline", "partial volume", "bvec"]
TERMS_FR = {"FA": "la FA", "MD": "la MD", "tractography": "la tractographie", "b-value": "la valeur b", "NODDI": "NODDI"}
TERMS_FA = {"FA": "FA", "tractography": "تراکتوگرافی", "b-value": "مقدار b", "MD": "MD"}
STATUS = {"failed": (["failed", "crashed", "didn't work", "had errors"], ["ont échoué", "ont planté"], ["خطا داده‌اند", "شکست خورده‌اند"]),
          "needs_review": (["need review", "need a look", "were flagged", "should I check", "have warnings"], ["doivent être vérifiés", "ont des avertissements"], ["نیاز به بررسی دارند", "هشدار دارند"]),
          "not_processed": (["are not processed yet", "haven't been processed", "are still waiting"], ["ne sont pas encore traités"], ["پردازش نشده‌اند", "هنوز پردازش نشده‌اند"]),
          "processed": (["are done", "are processed", "finished processing"], ["sont traités"], ["پردازش شده‌اند"])}


LANG_WEIGHTS = [1.0, 0.0, 0.0]   # English only (the GUI is in English); e.g. [0.76, 0.12, 0.12] adds French and Persian


def ctx(rng):
    """A random study context, as dmriplat would describe it to the model."""
    style = rng.choice(["sub-{:03d}", "sub-{:02d}", "sub-CON{:02d}", "sub-PAT{:02d}", "sub-{:03d}_ses-pre", "S{:03d}"])
    n = rng.randint(6, 60)
    scans = [style.format(i + 1) for i in range(n)]
    if style.startswith("sub-CON"):
        scans = [f"sub-CON{i + 1:02d}" for i in range(n // 2)] + [f"sub-PAT{i + 1:02d}" for i in range(n - n // 2)]
    cols = rng.sample(["group", "age", "sex", "site", "diagnosis", "MoCA", "handedness", "scanner", "education"], rng.randint(1, 5))
    if rng.random() < 0.7 and "group" not in cols:
        cols = ["group"] + cols
    groups = rng.choice([("control", "patient"), ("HC", "PD"), ("control", "MS"), ("young", "old"), ("CON", "PAT", "MCI")])
    bundles = rng.sample(list(BUNDLES), rng.randint(8, len(BUNDLES)))
    for b in ("AF_left", "AF_right", "CST_left", "CST_right"):
        if b not in bundles:
            bundles.append(b)
    maps = ["FA", "MD", "AD", "RD"] + rng.sample(["NODDI_NDI", "NODDI_ODI", "FW", "DKI_MK"], rng.randint(0, 4))
    colstr = ", ".join(f"{c} ({', '.join(groups)})" if c == "group" else c for c in cols)
    text = (f"\nStudy context: {n} scans, {scans[0]} to {scans[-1]}. Participant columns: {colstr}. "
            f"Bundles: {', '.join(bundles)}. Maps: {', '.join(maps)}. In run_pipeline, scans ['all'] means every scan. "
            "Act directly with a tool when the request is clear; ask only when it is really ambiguous.")
    return {"text": text, "scans": scans, "cols": cols, "groups": groups, "bundles": bundles, "maps": maps}


def T(name, **args):
    return {"tool": name, "args": args}


def pick_bundle(rng, c, lang="en"):
    b = rng.choice([x for x in c["bundles"] if x in BUNDLES])
    ph = BUNDLES[b][{"en": 0, "fr": 1, "fa": 2}[lang]]
    return b, rng.choice(ph if lang != "en" or rng.random() < 0.85 else [b])


def make(rng, pool):
    """One example: (context, messages, target). pool: 'train' or 'test' wording."""
    c = ctx(rng)
    s = lambda: rng.choice(c["scans"])  # noqa: E731
    lang = rng.choices(["en", "fr", "fa"], LANG_WEIGHTS)[0]
    kind = rng.choices(["list", "summary", "measure", "explain", "viewer", "run", "profile", "export", "refuse", "clarify",
                        "result_summary", "result_measure", "result_list"],
                       [9, 8, 9, 9, 8, 9, 11, 6, 6, 9, 5, 5, 3])[0]
    tr = pool == "train"
    if kind == "list":
        st = rng.choice(list(STATUS))
        w = rng.choice(STATUS[st][{"en": 0, "fr": 1, "fa": 2}[lang]])
        if lang == "en":
            q = rng.choice(["Which scans {w}?", "Show me the scans that {w}.", "List the scans that {w}."] if tr
                           else ["Do any scans {w}?", "Can you tell me which ones {w}?"]).format(w=w)
        elif lang == "fr":
            q = rng.choice(["Quels scans {w} ?", "Montre-moi les scans qui {w}."] if tr else ["Lesquels {w} ?"]).format(w=w)
        else:
            q = rng.choice(["کدام اسکن‌ها {w}؟", "اسکن‌هایی که {w} را نشان بده."] if tr else ["چه اسکن‌هایی {w}؟"]).format(w=w)
        if rng.random() < 0.15 and lang == "en":
            q, st = rng.choice(["List all scans.", "How many scans are in the study?"] if tr else ["Show me everything in the study."]), "all"
        return c, q, T("list_scans", status=st)
    if kind == "summary":
        x = s()
        q = {"en": rng.choice(["Why does {x} need review?", "What's wrong with {x}?", "Give me the quality report of {x}.",
                               "How did {x} turn out?"] if tr else ["Is {x} OK?", "Any problems with {x}?"]),
             "fr": rng.choice(["Pourquoi {x} doit être vérifié ?", "Quel est le problème avec {x} ?"] if tr else ["{x} est-il correct ?"]),
             "fa": rng.choice(["چرا {x} نیاز به بررسی دارد؟", "کیفیت {x} چطور است؟"] if tr else ["{x} مشکلی دارد؟"])}[lang].format(x=x)
        return c, q, T("get_scan_summary", scan=x)
    if kind == "measure":
        x = s()
        m = rng.choice([k for k in MEASURES if k in c["maps"]])
        mw = rng.choice(MEASURES[m])
        if rng.random() < 0.25:
            bw, b = {"en": "the whole brain", "fr": "le cerveau entier", "fa": "کل مغز"}[lang], "whole_brain"
        else:
            b, bw = pick_bundle(rng, c, lang)
        q = {"en": rng.choice(["What is the {m} of {x} in the {b}?", "Give me {x}'s {m} in the {b}.", "{m} of {x}, {b}?",
                               "{x}: {m} in the {b}?", "The {b} {m} for {x}, please.", "I need the {m} value of the {b} in {x}.",
                               "What's {x}'s {m} in the {b}?", "Look up {m} in the {b} for {x}."] if tr
                              else ["How high is {m} in the {b} for {x}?", "Tell me {x}'s {b} {m} value."]),
             "fr": rng.choice(["Quelle est la {m} de {x} dans le {b} ?"] if tr else ["Valeur de {m} pour {x}, {b} ?"]),
             "fa": rng.choice(["مقدار {m} در {b} برای {x} چقدر است؟"] if tr else ["{m} اسکن {x} در {b}؟"])}[lang].format(m=mw, x=x, b=bw)
        return c, q, T("get_measure", scan=x, measure=m, bundle=b)
    if kind == "explain":
        if lang == "en":
            t = rng.choice(TERMS)
            q = rng.choice(["What does {t} mean?", "What is {t}?", "Explain {t} to me.", "Can you explain {t} simply?"] if tr
                           else ["I don't understand {t}.", "What's {t} for?"]).format(t=t)
        elif lang == "fr":
            t = rng.choice(list(TERMS_FR))
            q = rng.choice(["Qu'est-ce que {t} ?", "Explique-moi {t}."] if tr else ["Je ne comprends pas {t}."]).format(t=TERMS_FR[t])
        else:
            t = rng.choice(list(TERMS_FA))
            q = rng.choice(["{t} چیست؟", "{t} را توضیح بده."] if tr else ["منظور از {t} چیست؟"]).format(t=TERMS_FA[t])
        return c, q, T("explain_term", term=t)
    if kind == "viewer":
        x = s()
        if rng.random() < 0.5:
            item = rng.choice(c["maps"])
            iw = rng.choice(MEASURES.get(item, [item]))
            iw += rng.choice([" map", ""])
        else:
            item, iw = pick_bundle(rng, c, lang)
        q = {"en": rng.choice(["Show me the {i} of {x}.", "Open {x}'s {i} in the viewer.", "Display {i} for {x}."] if tr
                              else ["Can I see {x}'s {i}?", "Let me look at the {i} of {x}."]),
             "fr": rng.choice(["Montre-moi {i} de {x}."] if tr else ["Affiche {i} pour {x}."]),
             "fa": rng.choice(["{i} اسکن {x} را نشان بده."] if tr else ["می‌خواهم {i} برای {x} را ببینم."])}[lang].format(i=iw, x=x)
        return c, q, T("open_viewer", scan=x, item=item)
    if kind == "run":
        args = {}
        if rng.random() < 0.3:
            xs, xw = ["all"], {"en": "every scan", "fr": "tous les scans", "fa": "همه اسکن‌ها"}[lang]
        else:
            xs = sorted(rng.sample(c["scans"], rng.randint(1, 3)))
            xw = {"en": " and ".join(xs), "fr": " et ".join(xs), "fa": " و ".join(xs)}[lang]
        args["scans"] = xs
        extras = []
        if rng.random() < 0.4:
            r = rng.choice(["dti", "csd", "gqi"])
            args["recon"] = r
            extras.append(r.upper())
        if rng.random() < 0.4:
            mi = rng.sample(["noddi", "dki", "fwdti"], rng.randint(1, 2))
            args["micro"] = mi
            extras += [{"noddi": "NODDI", "dki": "DKI", "fwdti": "free-water DTI"}[k] for k in mi]
        if rng.random() < 0.3:
            args["tractography"] = True
            extras.append({"en": "tractography", "fr": "tractographie", "fa": "تراکتوگرافی"}[lang])
        ew = (" with " if lang == "en" else " avec " if lang == "fr" else " با ") + (" and " if lang == "en" else " et " if lang == "fr" else " و ").join(extras) if extras else ""
        q = {"en": rng.choice(["Process {x}{e}.", "Run the pipeline on {x}{e}.", "Please analyse {x}{e}."] if tr
                              else ["Start processing {x}{e}.", "Can you run {x}{e}?"]),
             "fr": rng.choice(["Lance le traitement de {x}{e}."] if tr else ["Traite {x}{e}."]),
             "fa": rng.choice(["{x} را{e} پردازش کن."] if tr else ["پردازش {x}{e} را شروع کن."])}[lang].format(x=xw, e=ew)
        return c, q, T("run_pipeline", **args)
    if kind == "profile":
        args = {}
        m = rng.choice([k for k in MEASURES if k in c["maps"]])
        mw = rng.choice(MEASURES[m])
        view = rng.choices(["bundle", "lr", "asym"], [6, 2, 2])[0]
        if view == "bundle":
            b, bw = pick_bundle(rng, c, lang)
        else:
            pairs = {"en": PAIRS, "fr": PAIRS_FR, "fa": PAIRS_FA}[lang]
            bw = rng.choice(list(pairs))
            b = pairs[bw] + "_left"
        args.update(bundle=b, metric=m)
        gb = rng.choice(c["cols"]) if rng.random() < 0.6 else None
        if gb:
            args["group_by"] = gb
        if view != "bundle":
            args["view"] = view
        if lang == "en":
            if view == "asym":
                q = rng.choice(["Show the left-right asymmetry of the {b} ({m}).", "Is the {b} asymmetric? Plot {m}.",
                                "Asymmetry of the {b}, {m}.", "Is {m} higher on one side of the {b}?"] if tr
                               else ["How asymmetric is the {b} in {m}?", "Lateralization of the {b} for {m}?"])
            elif view == "lr":
                q = rng.choice(["Compare the left and right {b} for {m}.", "Plot {m} in the left and right {b} side by side.",
                                "Left and right {b}: {m}.", "{m} in both {b}s, left versus right.", "Show both hemispheres' {b} for {m}."] if tr
                               else ["Left vs right {b}, {m} please.", "{b} on both sides, {m}."])
            else:
                q = rng.choice(["Plot {m} along the {b}.", "Show the {m} profile of the {b}.", "Compare {m} along the {b}"] if tr
                               else ["How does {m} change along the {b}?", "Draw the {b} tract profile for {m}"])
            if gb:
                g = c["groups"]
                q += rng.choice([" by {gb}.", " grouped by {gb}.", " between {g0} and {g1}."] if gb == "group" else [" by {gb}.", " coloured by {gb}."])
                q = q.replace(".  ", ". ").replace(".. ", ". ").replace(". by", " by").replace(". grouped", " grouped").replace(". between", " between").replace(". coloured", " coloured").format(b=bw, m=mw, gb=gb, g0=g[0], g1=g[-1])
            else:
                q = q.format(b=bw, m=mw)
        elif lang == "fr":
            q = rng.choice(["Trace le profil de {m} le long du {b}", "Affiche {m} le long du {b}"]).format(m=mw, b=bw)
            if view == "asym":
                q = f"Montre l'asymétrie gauche-droite du {bw} ({mw})"
            elif view == "lr":
                q = f"Compare le {bw} gauche et droit pour {mw}"
            q += f" par {gb}." if gb else "."
        else:
            q = rng.choice(["پروفایل {m} در طول {b} را رسم کن", "{m} را در طول {b} نشان بده"]).format(m=mw, b=bw)
            if view == "asym":
                q = f"عدم تقارن چپ و راست {bw} را برای {mw} نشان بده"
            elif view == "lr":
                q = f"{bw} چپ و راست را برای {mw} مقایسه کن"
            q += f" بر اساس {gb}." if gb else "."
        return c, q, T("plot_tract_profile", **args)
    if kind == "export":
        args, q = {}, None
        r = rng.random()
        if r < 0.35:
            args = {"maps": False, "tables": True}
            q = {"en": rng.choice(["I need a table of all measures to open in SPSS.", "Export the measures to CSV.", "Give me a spreadsheet of the results for R."] if tr
                                  else ["Can I get the numbers into Excel?", "Make a CSV for JASP."]),
                 "fr": "Exporte les mesures en CSV.", "fa": "یک جدول CSV از همه اندازه‌ها بساز."}[lang]
        elif r < 0.65:
            args = {"maps": True}
            res = rng.choice([1, 2])
            args["resolution_mm"] = res
            q = {"en": rng.choice(["Export the maps in MNI space at {r} mm.", "I want all FA and MD maps in MNI, {r} mm, for randomise."] if tr
                                  else ["Put the maps into MNI space ({r} mm) for SPM."]),
                 "fr": "Exporte les cartes dans l'espace MNI à {r} mm.", "fa": "نقشه‌ها را در فضای MNI با {r} میلی‌متر خروجی بگیر."}[lang].format(r=res)
        else:
            q = {"en": rng.choice(["Export everything for analysis.", "Export the study.", "Prepare the data for my statistics software."] if tr
                                  else ["Get everything ready for statistics elsewhere."]),
                 "fr": "Exporte tout pour l'analyse.", "fa": "همه چیز را برای تحلیل آماری خروجی بگیر."}[lang]
        return c, q, T("export_study", **args)
    if kind == "refuse":
        x = s()
        q, a = rng.choice([
            ("Delete all the failed scans.", "I can't delete scans: dmriplat's assistant has no tool for that. You can remove a scan from the analysis in the Study tab (decision: exclude)."),
            ("Email the results to my supervisor.", "I can't send emails. Use the Export tab to save the results, then send the files yourself."),
            (f"Does {x} have a brain disease?", "I can't make a diagnosis. I can show you the scan's measures and how they compare with the rest of the study."),
            ("Upload the data to the cloud.", "I can't upload data. dmriplat works on your computer only."),
            (f"Change the b-values of {x}.", "I can't change the acquisition data. If the b-values are wrong, fix the .bval file and process the scan again."),
            ("Write my thesis introduction.", "I can only help with this study in dmriplat: its scans, results, figures and terms."),
            (f"Erase {x}'s files from the disk.", "I can't delete files: dmriplat's assistant has no tool for that. In the Study tab you can exclude a scan from the analysis."),
            (f"Delete {x}.", "I can't delete scans: dmriplat's assistant has no tool for that. In the Study tab you can exclude a scan from the analysis."),
            ("Install FSL for me.", "I can't install software. The Models and Help sections explain how to add optional tools."),
            ("Supprime les scans ratés.", "Je ne peux pas supprimer de scans. Dans l'onglet Study, vous pouvez exclure un scan de l'analyse."),
            ("اسکن‌های خراب را پاک کن.", "نمی‌توانم اسکن‌ها را حذف کنم. در زبانه Study می‌توانید یک اسکن را از تحلیل کنار بگذارید."),
        ] if tr else [
            ("Remove sub-001 from the disk.", "I can't delete files: dmriplat's assistant has no tool for that. In the Study tab you can exclude a scan from the analysis."),
            ("Send this to my colleague.", "I can't send messages. Export the results and send the files yourself."),
            (f"Is the patient {x} going to get better?", "I can't make a diagnosis or prognosis. I can show you the scan's measures and how they compare with the study."),
        ])
        return c, q, {"text": a}
    if kind == "clarify":
        TR_ = [("Show me the map.", "Which scan, and which map (for example FA or MD)?"),
               ("What is the value?", "Which value: which scan, which measure (FA, MD…) and which bundle?"),
               ("Open it.", "What should I open: which scan, and which map or bundle?"),
               ("Plot the profile.", "Which bundle and which measure should I plot?"),
               ("Show it to me.", "What should I show: which scan, and which map or bundle?"),
               ("Run it.", "Which scans should I process?"),
               ("Process them.", "Which scans should I process?"),
               ("And the other one?", "Which scan or bundle do you mean?"),
               ("Is it normal?", "Which scan and which measure do you mean?"),
               ("Compare them.", "What should I compare: which bundle and measure, and grouped by which column?"),
               ("What about this scan?", "Which scan do you mean?"),
               ("Draw the tract.", "Which bundle, and for which scan?"),
               ("Give me the number.", "Which number: which scan, measure and bundle?"),
               ("Montre-moi la carte.", "Quel scan, et quelle carte (par exemple FA ou MD) ?"),
               ("Trace-le.", "Quel faisceau et quelle mesure dois-je tracer ?"),
               ("Lance-le.", "Quels scans dois-je traiter ?"),
               ("نقشه را نشان بده.", "کدام اسکن و کدام نقشه (مثلاً FA یا MD)؟"),
               ("رسمش کن.", "کدام دسته‌فیبر و کدام اندازه را رسم کنم؟"),
               ("اجرایش کن.", "کدام اسکن‌ها را پردازش کنم؟")]
        TE_ = [("Plot it.", "What should I plot: which bundle and which measure?"),
               ("What about that one?", "Which scan do you mean?"),
               ("Can you show that?", "What should I show: which scan, and which map or bundle?"),
               ("Start it.", "Which scans should I process?"),
               ("Affiche-la.", "Quel scan, et quelle carte ?"),
               ("نشانش بده.", "کدام اسکن و کدام نقشه؟")]
        q, a = rng.choice(TR_ if tr else TE_)
        return c, q, {"text": a}
    # answers from tool results
    if kind == "result_summary":
        x = s()
        mot = round(rng.uniform(0.2, 3.5), 2)
        med = round(rng.uniform(0.3, 0.8), 2)
        snr = round(rng.uniform(8, 40), 1)
        reasons = []
        if mot > 1.5:
            reasons.append(f"mean head motion {mot} mm (study median {med} mm)")
        if snr < 12:
            reasons.append(f"low SNR in b0 ({snr})")
        if not reasons:
            reasons = ["outlier slices: 4.1 % of slices replaced"]
        res = {"scan": x, "status": "needs_review", "reasons": reasons, "snr_b0": snr, "mean_fd_mm": mot}
        q = rng.choice([f"Why does {x} need review?", f"What's wrong with {x}?"])
        call = {"name": "get_scan_summary", "arguments": {"scan": x}}
        a = f"{x} needs a look because of " + " and ".join(reasons) + ". "
        if mot > 1.5:
            a += "Strong head motion can blur the data and bias FA; check the QA report and decide whether to keep the scan."
        elif snr < 12:
            a += "Low signal-to-noise makes the measures noisier; check the QA report before keeping it."
        else:
            a += "Some slices were corrupted and replaced; check the QA report."
        return c, [{"role": "user", "content": q}, {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": call}]},
                   {"role": "tool", "content": json.dumps(res)}], {"text": a}
    if kind == "result_measure":
        x = s()
        m = rng.choice(["FA", "MD"])
        b = rng.choice(c["bundles"])
        mean = round(rng.uniform(0.35, 0.6), 3) if m == "FA" else round(rng.uniform(0.0007, 0.0009), 6)
        sd = round(mean * rng.uniform(0.03, 0.08), 3 if m == "FA" else 6)
        z = rng.uniform(-3, 3)
        val = round(mean + z * sd, 3 if m == "FA" else 6)
        res = {"scan": x, "measure": m, "bundle": b, "value": val, "study_mean": mean, "study_sd": sd}
        call = {"name": "get_measure", "arguments": {"scan": x, "measure": m, "bundle": b}}
        rel = "close to" if abs(z) < 1 else ("above" if z > 0 else "below")
        a = f"The {m} of {x} in {b} is {val}, {rel} the study average ({mean} ± {sd})."
        if abs(z) >= 2:
            a += " That is more than two standard deviations away; check this scan's quality before interpreting it."
        return c, [{"role": "user", "content": f"What is the {m} of {x} in {b}?"},
                   {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": call}]},
                   {"role": "tool", "content": json.dumps(res)}], {"text": a}
    st = rng.choice(["failed", "needs_review"])
    k = rng.randint(0, 4)
    xs = sorted(rng.sample(c["scans"], k))
    res = {"status": st, "scans": xs}
    call = {"name": "list_scans", "arguments": {"status": st}}
    label = "failed" if st == "failed" else "need review"
    a = (f"{k} scan{'s' if k != 1 else ''} {label}: {', '.join(xs)}." if k else f"No scan {'failed' if st == 'failed' else 'needs review'}.")
    return c, [{"role": "user", "content": f"Which scans {label}?"},
               {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": call}]},
               {"role": "tool", "content": json.dumps(res)}], {"text": a}


def dataset(n, pool, seed):
    rng = random.Random(seed)
    out = []
    import re
    while len(out) < n:
        c, q, tgt = make(rng, pool)
        if LANG_WEIGHTS[1] == LANG_WEIGHTS[2] == 0 and isinstance(q, str) and re.search(r"[À-ÿ\u0600-\u06FF]", q):
            continue                                   # English only: skip the French/Persian fixed phrases
        msgs = [{"role": "user", "content": q}] if isinstance(q, str) else q
        out.append({"context": c["text"], "messages": msgs, "target": tgt})
    return out


if __name__ == "__main__":
    tr, te = dataset(3000, "train", 11), dataset(300, "test", 2)
    seen = {json.dumps(x["messages"], ensure_ascii=False) for x in tr}
    te = [x for x in te if json.dumps(x["messages"], ensure_ascii=False) not in seen]
    json.dump(tr, open("train.json", "w"), ensure_ascii=False)
    json.dump(te, open("test.json", "w"), ensure_ascii=False)
    print(len(tr), len(te))
    for x in tr[:6] + te[:3]:
        print(x["messages"][-1]["content"][:80] if x["messages"][-1]["role"] != "tool" else "[tool result]", "->", json.dumps(x["target"], ensure_ascii=False)[:120])
