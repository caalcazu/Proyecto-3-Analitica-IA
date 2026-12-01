import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from openai import OpenAI
from groq import Groq

st.set_page_config(page_title='ADI-CV Copilot', layout='wide')
st.title('📦 ADI-CV Demand Planning Copilot')

st.sidebar.header('IA Generativa')
provider = st.sidebar.selectbox('Proveedor', ['Groq','OpenAI'])
api_key = st.sidebar.text_input('API Key', type='password')

uploaded = st.file_uploader('Cargue Excel o CSV', type=['xlsx','xls','csv'])

if uploaded:
    if uploaded.name.lower().endswith(('xlsx','xls')):
        xls = pd.ExcelFile(uploaded)
        sheet = st.sidebar.selectbox('Hoja', xls.sheet_names)
        df = pd.read_excel(uploaded, sheet_name=sheet)
    else:
        df = pd.read_csv(uploaded)

    sku = st.sidebar.selectbox('Columna SKU', df.columns)
    demanda_cols = st.sidebar.multiselect('Columnas demanda',[c for c in df.columns if c != sku], default=[c for c in df.columns if c != sku])

    adi_lim = st.sidebar.number_input('Límite ADI', value=1.32)
    cv_lim = st.sidebar.number_input('Límite CV', value=0.70)

    temp = df[[sku] + demanda_cols].copy()
    temp[demanda_cols] = temp[demanda_cols].apply(pd.to_numeric, errors='coerce').fillna(0)

    resultados = []
    for _, r in temp.iterrows():
        serie = r[demanda_cols].astype(float).values
        pos = np.sum(serie > 0)
        adi = len(serie)/pos if pos > 0 else len(serie)
        pp = serie[serie > 0]
        cv = np.std(pp)/np.mean(pp) if len(pp)>0 and np.mean(pp)>0 else 0

        if adi <= adi_lim and cv <= cv_lim:
            cat, met = 'Suave','Holt-Winters'
        elif adi > adi_lim and cv <= cv_lim:
            cat, met = 'Intermitente','Croston'
        elif adi <= adi_lim and cv > cv_lim:
            cat, met = 'Erratico','SBA'
        else:
            cat, met = 'Irregular','TSB'

        resultados.append([r[sku], adi, cv, cat, met])

    res = pd.DataFrame(resultados, columns=['SKU','ADI','CV','Categoria','Metodo'])
    st.dataframe(res, use_container_width=True)

    fig = px.scatter(res, x='CV', y='ADI', color='Categoria', hover_data=['SKU','Metodo'])
    fig.add_vline(x=cv_lim, line_color='red')
    fig.add_hline(y=adi_lim, line_color='red')
    st.plotly_chart(fig, use_container_width=True)

    resumen = f'Total SKU:{len(res)}; ADI promedio:{res.ADI.mean():.2f}; CV promedio:{res.CV.mean():.2f}'

    def llm(prompt):
        if provider=='Groq':
            client = Groq(api_key=api_key)
            r = client.chat.completions.create(model='llama-3.3-70b-versatile', messages=[{'role':'user','content':prompt}])
            return r.choices[0].message.content
        client = OpenAI(api_key=api_key)
        r = client.chat.completions.create(model='gpt-4o-mini', messages=[{'role':'user','content':prompt}])
        return r.choices[0].message.content

    if api_key and st.button('Generar Hallazgos'):
        hall = llm('Analiza este resultado ADI-CV y entrega hallazgos ejecutivos: ' + resumen)
        st.session_state['hall'] = hall
        st.markdown(hall)

    if 'hall' in st.session_state:
        st.download_button('Exportar Hallazgos', st.session_state['hall'], 'hallazgos.txt')

    pregunta = st.text_area('Pregunte al asistente sobre el EDA')
    if api_key and st.button('Consultar IA'):
        contexto = res.head(500).to_csv(index=False)
        respuesta = llm(
            'Contexto: ' + contexto +
            '\nPregunta: ' + pregunta
        )    
        st.markdown(respuesta)
