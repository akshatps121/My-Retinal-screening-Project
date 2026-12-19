import io, json, sqlite3
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import cv2
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import tensorflow as tf
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm

ROOT=Path(__file__).parent
DB=ROOT/"retinaai_history.db"
MODEL_CANDIDATES=[ROOT/"models/retinal_dr_screening_model.keras",
 ROOT/"models/best_retinal_dr_model.keras",ROOT/"models/retinal_dr_screening_model.h5"]
METRICS_PATH=ROOT/"outputs/evaluation_metrics.json"
PREDICTIONS_PATH=ROOT/"outputs/validation_predictions.csv"
QUALITY_PATH=ROOT/"outputs/aptos_quality_features.csv"
HISTORY_PATH=ROOT/"outputs/training_history.csv"
GRADE_NAMES={0:"No DR",1:"Mild",2:"Moderate",3:"Severe",4:"Proliferative DR"}
GRADE_COLORS={"No DR":"#0D9488","Mild":"#EAB308","Moderate":"#F97316","Severe":"#EF4444","Proliferative DR":"#7C3AED"}

st.set_page_config(page_title="RetinaAI | Clinical Research Dashboard",page_icon="👁️",layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root{color-scheme:light}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:#F3F6FA;color:#172B4D}
.block-container{max-width:1480px;padding:1.4rem 2rem 3rem}
h1,h2,h3{font-family:'Manrope',sans-serif;color:#142B45;font-weight:750}
section[data-testid="stSidebar"]{background:#10243B}
section[data-testid="stSidebar"] *{color:#EAF2F8}
section[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:8px 10px;border-radius:9px}
.hero{padding:26px 30px;border-radius:20px;background:linear-gradient(115deg,#102A43,#15566B 58%,#138A83);color:white;margin-bottom:20px}
.hero h1{color:white!important;font-size:2.15rem;margin:0}
.hero p{color:#E8F4F5;margin:5px 0 0}
.panel{background:white;border:1px solid #E2E8F0;border-radius:16px;padding:18px 20px;box-shadow:0 4px 16px #1428460A}
.muted{color:#64748B;font-size:.88rem}
div[data-testid="stMetric"]{background:white;border:1px solid #E2E8F0;border-radius:13px;padding:12px}
.stButton button,.stDownloadButton button{border-radius:10px;font-weight:700;min-height:42px}
.stButton button[kind="primary"]{background:#087F78;border-color:#087F78}
[data-testid="stFileUploader"]{background:white;border:1px dashed #9CB7C5;border-radius:13px}
hr{border-color:#E2E8F0}
</style>
""",unsafe_allow_html=True)

def init_db():
    with sqlite3.connect(DB) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS screenings(
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, patient_id TEXT,
        patient_name TEXT, age INTEGER, sex TEXT, image_name TEXT, grade INTEGER,
        grade_name TEXT, confidence REAL, brightness REAL, contrast REAL, sharpness REAL,
        probabilities TEXT, note TEXT)""")
init_db()

@st.cache_resource
def load_model(path): return tf.keras.models.load_model(path)

def get_model():
    for p in MODEL_CANDIDATES:
        if p.exists():
            try:return load_model(str(p)),p.name
            except Exception as e:return None,f"Model load error: {e}"
    return None,None

def quality_metrics(image):
    arr=np.asarray(image.convert("RGB"))
    gray=cv2.cvtColor(arr,cv2.COLOR_RGB2GRAY)
    return {"Brightness":float(gray.mean()),"Contrast":float(gray.std()),
            "Sharpness":float(cv2.Laplacian(gray,cv2.CV_64F).var())}

def predict(model,image):
    arr=np.asarray(image.convert("RGB").resize((224,224)),dtype=np.float32)
    # Keep preprocessing consistent with the preprocessing used during model training.
    probs=np.asarray(model.predict(arr[None,...],verbose=0)[0],dtype=float)
    if probs.size!=5: raise ValueError(f"Expected 5 output classes, received {probs.size}.")
    if not np.isfinite(probs).all(): raise ValueError("Model returned non-finite probabilities.")
    grade=int(np.argmax(probs))
    return grade,probs

def gradcam(model,image):
    """Grad-CAM using the nested MobileNetV2 feature map in this uploaded model."""
    # The uploaded classifier wraps MobileNetV2 as a nested Functional model;
    # its convolutional layers are not listed among the outer model's layers.
    candidates=[layer for layer in model.layers
                if isinstance(layer,tf.keras.Model)
                and getattr(layer.output,"shape",None) is not None
                and len(layer.output.shape)==4]
    if candidates:
        target=candidates[-1]
        feature_tensor=target.output
    else:
        conv_layers=[layer for layer in model.layers
                     if isinstance(layer,tf.keras.layers.Conv2D)]
        if not conv_layers:
            raise ValueError("No reachable 4-D feature map was found for Grad-CAM.")
        feature_tensor=conv_layers[-1].output
    probe=tf.keras.Model(model.inputs,[feature_tensor,model.output])
    x=np.asarray(image.convert("RGB").resize((224,224)),dtype=np.float32)[None,...]
    with tf.GradientTape() as tape:
        fmap,preds=probe(x,training=False)
        class_idx=tf.argmax(preds[0])
        score=preds[:,class_idx]
    grads=tape.gradient(score,fmap)
    if grads is None: raise ValueError("Could not calculate gradients for the selected layer.")
    weights=tf.reduce_mean(grads,axis=(1,2))
    cam=tf.reduce_sum(fmap[0]*weights[0],axis=-1)
    cam=tf.maximum(cam,0)
    mx=tf.reduce_max(cam)
    cam=cam/(mx+1e-8)
    cam=cv2.resize(cam.numpy(),(image.width,image.height))
    heat=np.uint8(255*cam)
    heat=cv2.applyColorMap(heat,cv2.COLORMAP_JET)
    original=np.asarray(image.convert("RGB"))
    overlay=cv2.addWeighted(original,0.62,cv2.cvtColor(heat,cv2.COLOR_BGR2RGB),0.38,0)
    return Image.fromarray(overlay)

def save_screening(record):
    with sqlite3.connect(DB) as con:
        con.execute("""INSERT INTO screenings(created_at,patient_id,patient_name,age,sex,image_name,grade,grade_name,confidence,brightness,contrast,sharpness,probabilities,note)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",record)

def get_history():
    with sqlite3.connect(DB) as con:
        return pd.read_sql_query("SELECT * FROM screenings ORDER BY id DESC",con)

def make_pdf(row,image_bytes=None):
    buf=io.BytesIO(); doc=SimpleDocTemplate(buf,pagesize=A4,rightMargin=18*mm,leftMargin=18*mm,topMargin=16*mm,bottomMargin=16*mm)
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name="SmallGrey",parent=styles["Normal"],textColor=colors.HexColor("#64748B"),fontSize=8))
    story=[Paragraph("RetinaAI — Retinal Image Screening Report",styles["Title"]),
      Paragraph("Educational research prototype | Not a medical diagnosis",styles["SmallGrey"]),Spacer(1,8*mm)]
    data=[["Patient field","Recorded value"],["Patient ID",str(row["patient_id"])],["Name",str(row["patient_name"])],
          ["Age / Sex",f'{row["age"]} / {row["sex"]}'],["Assessment date",str(row["created_at"])],
          ["Image file",str(row["image_name"])],["Predicted DR grade",f'{row["grade"]} — {row["grade_name"]}'],
          ["Top-class probability",f'{float(row["confidence"]):.1%}'],
          ["Brightness / Contrast",f'{float(row["brightness"]):.2f} / {float(row["contrast"]):.2f}'],
          ["Laplacian sharpness",f'{float(row["sharpness"]):.2f}']]
    table=Table(data,colWidths=[55*mm,110*mm])
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#102A43")),("TEXTCOLOR",(0,0),(-1,0),colors.white),
      ("GRID",(0,0),(-1,-1),.4,colors.HexColor("#D9E2EC")),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F4F7FB")]),
      ("PADDING",(0,0),(-1,-1),8),("VALIGN",(0,0),(-1,-1),"MIDDLE")]))
    story += [table,Spacer(1,7*mm),Paragraph("Model class probabilities",styles["Heading2"])]
    probs=json.loads(row["probabilities"])
    pdata=[["Grade","Probability"]]+[[GRADE_NAMES[i],f"{float(probs[i]):.2%}"] for i in range(5)]
    pt=Table(pdata,colWidths=[75*mm,75*mm]);pt.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#DCEFEB")),("GRID",(0,0),(-1,-1),.4,colors.grey),("PADDING",(0,0),(-1,-1),7)]))
    story += [pt,Spacer(1,6*mm),Paragraph("Notes: "+(str(row["note"]) or "—"),styles["Normal"]),Spacer(1,5*mm),
      Paragraph("Interpretation and limitations",styles["Heading2"]),
      Paragraph("The result is generated by an experimental deep-learning model and is provided only for academic demonstration. Brightness, contrast and Laplacian sharpness are simple image statistics, not clinically validated image-quality scores. Model output must not be used for diagnosis, treatment, or clinical decisions. A qualified eye-care professional must assess the patient.",styles["Normal"])]
    doc.build(story);buf.seek(0);return buf.getvalue()

def metric_card(label,value,sub=""):
    st.markdown(f'<div class="panel"><div class="muted">{label}</div><div style="font-size:1.65rem;font-weight:800;color:#102A43">{value}</div><div class="muted">{sub}</div></div>',unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 👁️ RetinaAI")
    st.caption("Retinal image research dashboard")
    page=st.radio("WORKSPACE",["Overview","New Screening","Patient History","Model Performance","Project & Safety"])
    st.divider()
    st.caption("Dataset · APTOS 2019")
    st.caption("Architecture · MobileNetV2")
    st.caption("Input · 224 × 224 RGB")

st.markdown('<div class="hero"><h1>RetinaAI</h1><p>Retinal image quality indicators and diabetic retinopathy severity screening</p></div>',unsafe_allow_html=True)

if page=="Overview":
    df=get_history()
    st.subheader("Research dashboard")
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Saved screenings",len(df))
    c2.metric("Registered patients",df.patient_id.nunique() if len(df) else 0)
    c3.metric("Most recent grade",df.iloc[0].grade_name if len(df) else "—")
    c4.metric("Model status","Available" if get_model()[0] is not None else "Not installed")
    left,right=st.columns([1.25,.75])
    with left:
        st.markdown("### Recent screening activity")
        if len(df):
            st.dataframe(df[["created_at","patient_id","patient_name","grade_name","confidence"]].head(8),use_container_width=True,hide_index=True)
        else: st.info("No screening records yet. Start with New Screening.")
    with right:
        st.markdown("### Five DR severity grades")
        for i,n in GRADE_NAMES.items(): st.markdown(f"**{i} · {n}**")
    st.markdown("### Workflow")
    st.write("Register patient → upload fundus image → inspect image statistics → run the trained model → review prediction and Grad-CAM (if supported) → save the session → generate PDF report.")

elif page=="New Screening":
    st.subheader("Patient registration and image assessment")
    with st.form("patient_form"):
        a,b,c=st.columns(3)
        with a: pid=st.text_input("Patient ID *",placeholder="e.g. P-001")
        with b: pname=st.text_input("Patient name *")
        with c: age=st.number_input("Age",min_value=0,max_value=120,value=30)
        d,e=st.columns(2)
        with d: sex=st.selectbox("Sex",["Not specified","Female","Male","Other"])
        with e: note=st.text_input("Research notes (optional)")
        uploaded=st.file_uploader("Upload retinal fundus image",type=["jpg","jpeg","png","tif","tiff"])
        submitted=st.form_submit_button("Analyse and save screening",type="primary")
    if submitted:
        if not pid.strip() or not pname.strip(): st.error("Enter both Patient ID and patient name.")
        elif uploaded is None: st.error("Please upload a retinal fundus image.")
        else:
            try:
                img=Image.open(uploaded).convert("RGB")
                q=quality_metrics(img)
                model,model_name=get_model()
                if model is None:
                    st.error("No trained model was found. Add your trained .keras or .h5 file to the models folder. Image statistics can be inspected, but no grade has been saved.")
                else:
                    with st.spinner("Running model inference..."):
                        grade,probs=predict(model,img)
                    record=(datetime.now().strftime("%Y-%m-%d %H:%M:%S"),pid.strip(),pname.strip(),int(age),sex,uploaded.name,grade,GRADE_NAMES[grade],float(probs.max()),q["Brightness"],q["Contrast"],q["Sharpness"],json.dumps(probs.tolist()),note.strip())
                    save_screening(record)
                    st.session_state["last_result"]={"image":img,"record":record,"probs":probs,"model_name":model_name}
                    st.success("Screening saved to local history.")
            except Exception as ex: st.error(f"Could not process image: {ex}")
    result=st.session_state.get("last_result")
    if result:
        r=result["record"];img=result["image"];probs=result["probs"]
        st.divider();st.markdown("### Screening result")
        l,rr=st.columns([.85,1.15])
        with l:
            st.image(img,caption="Uploaded fundus image",use_container_width=True)
            st.markdown(f"**Patient:** {r[2]} · `{r[1]}`")
        with rr:
            st.markdown(f"## {r[6]} · {r[7]}")
            st.metric("Top-class probability",f"{r[8]:.1%}")
            qcols=st.columns(3)
            qcols[0].metric("Brightness",f"{r[9]:.1f}")
            qcols[1].metric("Contrast",f"{r[10]:.1f}")
            qcols[2].metric("Sharpness",f"{r[11]:.1f}")
            p_df=pd.DataFrame({"DR grade":[GRADE_NAMES[i] for i in range(5)],"Probability":probs})
            fig=px.bar(p_df,x="DR grade",y="Probability",color="DR grade",color_discrete_map=GRADE_COLORS,text=p_df.Probability.map(lambda x:f"{x:.1%}"))
            fig.update_layout(showlegend=False,yaxis_tickformat=".0%",yaxis_range=[0,1],height=330,plot_bgcolor="white",paper_bgcolor="white")
            st.plotly_chart(fig,use_container_width=True)
        with st.expander("Grad-CAM visual explanation (experimental)"):
            model,_=get_model()
            if model:
                try:
                    overlay=gradcam(model,img)
                    st.image(overlay,caption="Grad-CAM heatmap overlay. Highlighted regions indicate model attention, not confirmed lesions.",use_container_width=True)
                except Exception as ex: st.warning(f"Grad-CAM is unavailable for this model structure: {ex}")
        # Report from saved database row
        df=get_history(); saved=df.iloc[0].to_dict()
        st.download_button("Download screening PDF report",make_pdf(saved),"RetinaAI_Screening_Report.pdf","application/pdf",type="primary")
        st.warning("Educational research output only — not a diagnosis. Seek qualified clinical assessment.")

elif page=="Patient History":
    st.subheader("Saved screening history")
    df=get_history()
    if df.empty: st.info("No saved records yet.")
    else:
        f1,f2=st.columns(2)
        with f1: query=st.text_input("Search by patient ID or name")
        with f2: grade_filter=st.selectbox("Filter by grade",["All"]+list(GRADE_NAMES.values()))
        view=df.copy()
        if query: view=view[view.patient_id.str.contains(query,case=False,na=False)|view.patient_name.str.contains(query,case=False,na=False)]
        if grade_filter!="All": view=view[view.grade_name==grade_filter]
        st.dataframe(view[["id","created_at","patient_id","patient_name","age","grade_name","confidence","image_name"]],use_container_width=True,hide_index=True)
        st.download_button("Export filtered history CSV",view.to_csv(index=False),"RetinaAI_Screening_History.csv","text/csv")
        ids=view.id.tolist()
        if ids:
            selected=st.selectbox("Select a screening to create its PDF report",ids,format_func=lambda x:f"Record #{x} · {view.loc[view.id==x,'patient_name'].iloc[0]} · {view.loc[view.id==x,'grade_name'].iloc[0]}")
            row=view[view.id==selected].iloc[0].to_dict()
            st.download_button("Download selected PDF report",make_pdf(row),f"RetinaAI_Report_{selected}.pdf","application/pdf")
        st.caption("Records are stored in a local SQLite database on this computer/server. Do not enter identifiable patient information into a public deployment.")

elif page=="Model Performance":
    st.subheader("Model evaluation")
    if METRICS_PATH.exists():
        try:
            m=json.loads(METRICS_PATH.read_text())
            labels=[("Accuracy","accuracy"),("Macro F1","macro_f1"),("Quadratic weighted kappa","quadratic_weighted_kappa"),("Validation samples","validation_samples")]
            cols=st.columns(4)
            for col,(label,key) in zip(cols,labels):
                val=m.get(key)
                col.metric(label,f"{val:.4f}" if isinstance(val,(float,int)) and key!="validation_samples" else (f"{val:,}" if isinstance(val,int) else "—"))
        except Exception as ex: st.error(f"Metrics file could not be read: {ex}")
    else: st.info("No evaluation_metrics.json found. Copy the measured notebook output into outputs/.")
    if PREDICTIONS_PATH.exists():
        try:
            pred=pd.read_csv(PREDICTIONS_PATH)
            if {"actual_grade","predicted_grade"}.issubset(pred.columns):
                pred=pred.dropna(subset=["actual_grade","predicted_grade"]).astype({"actual_grade":int,"predicted_grade":int})
                cm=pd.crosstab(pred.actual_grade,pred.predicted_grade).reindex(index=range(5),columns=range(5),fill_value=0)
                cm.index=[GRADE_NAMES[i] for i in range(5)];cm.columns=[GRADE_NAMES[i] for i in range(5)]
                st.markdown("### Confusion matrix")
                st.plotly_chart(px.imshow(cm,text_auto=True,aspect="auto",color_continuous_scale="Blues",labels={"x":"Predicted","y":"Actual","color":"Samples"}),use_container_width=True)
                st.dataframe(pred.head(100),use_container_width=True)
            else: st.warning("Predictions CSV requires actual_grade and predicted_grade columns.")
        except Exception as ex: st.warning(f"Predictions could not be loaded: {ex}")
    if QUALITY_PATH.exists():
        try:
            qdf=pd.read_csv(QUALITY_PATH);fields=[x for x in ["brightness","contrast","sharpness"] if x in qdf]
            if fields:
                field=st.selectbox("Image-quality distribution",fields)
                st.plotly_chart(px.histogram(qdf,x=field,nbins=35),use_container_width=True)
        except Exception as ex: st.warning(f"Quality data unavailable: {ex}")
    if HISTORY_PATH.exists():
        try:
            hist=pd.read_csv(HISTORY_PATH);st.markdown("### Training curves")
            if {"accuracy","val_accuracy"}.issubset(hist):
                fig=go.Figure();fig.add_trace(go.Scatter(y=hist.accuracy,name="Training accuracy"));fig.add_trace(go.Scatter(y=hist.val_accuracy,name="Validation accuracy"));fig.update_layout(xaxis_title="Epoch",yaxis_title="Accuracy");st.plotly_chart(fig,use_container_width=True)
            if {"loss","val_loss"}.issubset(hist):
                fig=go.Figure();fig.add_trace(go.Scatter(y=hist.loss,name="Training loss"));fig.add_trace(go.Scatter(y=hist.val_loss,name="Validation loss"));fig.update_layout(xaxis_title="Epoch",yaxis_title="Loss");st.plotly_chart(fig,use_container_width=True)
        except Exception as ex: st.warning(f"Training history unavailable: {ex}")

else:
    st.subheader("Project details and responsible use")
    st.markdown("""
**Project:** Retinal Image Quality Assessment and Diabetic Retinopathy Screening Using Deep Learning

- Dataset: APTOS 2019 Blindness Detection
- Intended classes: No DR, Mild, Moderate, Severe and Proliferative DR
- Model family: MobileNetV2 transfer learning
- Input size: 224 × 224 RGB
- Stack: Python, TensorFlow/Keras, OpenCV, Streamlit, Pandas, Plotly and SQLite

**Image indicators**
- Brightness: mean grayscale intensity.
- Contrast: standard deviation of grayscale intensity.
- Sharpness: variance of the Laplacian (a rough blur indicator).
""")
    st.warning("This is a student research prototype, not a medical device. It has not been clinically validated. Predictions must not guide diagnosis, referral, or treatment.")
    st.markdown("### Model compatibility")
    st.write("Place the trained model in the `models` folder using one of the supported filenames. The inference code resizes to 224 × 224 and passes RGB pixel values in the 0–255 range. If your training notebook used MobileNetV2 `preprocess_input` or another normalization, update inference preprocessing to match it exactly.")
    st.markdown("### Local data and privacy")
    st.write("Screening records are saved in a local SQLite database. For a college demonstration, use fictional/sample patient details. Do not deploy publicly with real patient data without appropriate security, consent, access control and institutional approval.")
