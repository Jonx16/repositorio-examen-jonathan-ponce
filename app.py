import re
import html
import json
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model

# Configuración de la página
st.set_page_config(
    page_title="HelpDesk AI - Enrutador Inteligente de Tickets",
    page_icon="🎧",
    layout="wide"
)

# ---------------------------------------------------------
# 1. Carga de modelo, vocabulario y metadatos (en caché)
# ---------------------------------------------------------
@st.cache_resource
def cargar_modelo():
    return load_model("modelo.keras")

@st.cache_data
def cargar_configuracion():
    with open("tokenizer_config.json", "r", encoding="utf-8") as f:
        tokenizer_cfg = json.load(f)
    try:
        with open("model_metadata.json", "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except FileNotFoundError:
        metadata = {}
    return tokenizer_cfg, metadata

# ---------------------------------------------------------
# 2. Preprocesamiento idéntico al notebook de Colab
# ---------------------------------------------------------
def limpiar_texto(texto: str) -> str:
    texto = html.unescape(str(texto))
    texto = re.sub(r"<.*?>", " ", texto)
    texto = re.sub(r"http\S+|www\S+", " ", texto)
    texto = texto.lower()
    texto = re.sub(r"[^a-z0-9áéíóúüñ\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto

def textos_a_secuencias(textos, vocab, max_len):
    secuencias = np.zeros((len(textos), max_len), dtype=np.int32)
    for i, texto in enumerate(textos):
        palabras = texto.split()[:max_len]
        for j, palabra in enumerate(palabras):
            secuencias[i, j] = vocab.get(palabra, 1)  # 1 = <OOV>
    return secuencias

# ---------------------------------------------------------
# 3. Reglas de negocio (Valor agregado de HelpDesk AI)
# ---------------------------------------------------------
PROTOCOLOS_DEPARTAMENTO = {
    "Seguridad y Fraude": {
        "prioridad": "🔴 CRÍTICA (P1)",
        "sla": "Menos de 15 minutos",
        "cola": "seguridad-fraude@helpdesk-ai.com",
        "accion": "Bloquear preventivamente credenciales/tarjetas comprometidas y escalar de inmediato al equipo de Prevención de Fraude.",
        "respuesta": (
            "Estimado cliente,\n\n"
            "Hemos recibido su reporte con prioridad CRÍTICA y lo hemos asignado de inmediato a nuestro "
            "Departamento de Seguridad y Fraude. Por su protección, nuestro equipo ya está verificando "
            "los movimientos recientes y el estado de su cuenta.\n\n"
            "Un especialista en seguridad se pondrá en contacto con usted en menos de 15 minutos para "
            "confirmar el bloqueo preventivo y asegurar sus fondos.\n\n"
            "Atentamente,\nEquipo de Seguridad y Fraude | HelpDesk AI"
        ),
    },
    "Facturación y Reembolsos": {
        "prioridad": "🟠 ALTA (P2)",
        "sla": "Menos de 4 horas",
        "cola": "facturacion@helpdesk-ai.com",
        "accion": "Auditar el cobro reportado, verificar comisiones o cargos duplicados e iniciar el flujo de reembolso si corresponde.",
        "respuesta": (
            "Estimado cliente,\n\n"
            "Gracias por comunicarse con nosotros. Su solicitud sobre cargos o reembolsos ha sido "
            "enrutada al Departamento de Facturación y Reembolsos con prioridad ALTA.\n\n"
            "Nuestro equipo revisará el detalle de la transacción y le notificará el estado de su "
            "reembolso o ajuste en un plazo máximo de 4 horas hábiles.\n\n"
            "Atentamente,\nDepartamento de Facturación | HelpDesk AI"
        ),
    },
    "Tarjetas y Pagos": {
        "prioridad": "🟡 MEDIA-ALTA (P2)",
        "sla": "Menos de 6 horas",
        "cola": "tarjetas-pagos@helpdesk-ai.com",
        "accion": "Revisar estado de la tarjeta (física/virtual), límites de pago, PIN o rechazos en terminales POS/ATM.",
        "respuesta": (
            "Estimado cliente,\n\n"
            "Hemos recibido su consulta relacionada con su tarjeta o método de pago y la hemos derivado "
            "a nuestro equipo especializado de Tarjetas y Pagos.\n\n"
            "Estamos verificando la configuración y estado de su tarjeta para resolver el inconveniente "
            "lo antes posible. Recibirá una actualización detallada en menos de 6 horas.\n\n"
            "Atentamente,\nSoporte de Tarjetas y Pagos | HelpDesk AI"
        ),
    },
    "Transferencias y Depósitos": {
        "prioridad": "🟡 MEDIA (P3)",
        "sla": "Menos de 8 horas",
        "cola": "transferencias@helpdesk-ai.com",
        "accion": "Rastrear el comprobante en la red interbancaria, validar estado de recargas pendientes y confirmar acreditación.",
        "respuesta": (
            "Estimado cliente,\n\n"
            "Su ticket sobre transferencias o depósitos ha sido asignado al Departamento de "
            "Transferencias y Depósitos.\n\n"
            "Actualmente estamos rastreando el estado de su operación en el sistema bancario para "
            "confirmar su acreditación. Le responderemos con el comprobante y seguimiento en un "
            "plazo máximo de 8 horas.\n\n"
            "Atentamente,\nOperaciones y Transferencias | HelpDesk AI"
        ),
    },
    "Cuenta y Soporte General": {
        "prioridad": "🟢 NORMAL (P4)",
        "sla": "Menos de 24 horas",
        "cola": "soporte-general@helpdesk-ai.com",
        "accion": "Atender consulta administrativa sobre apertura, configuración de cuenta, límites o uso de la aplicación.",
        "respuesta": (
            "Estimado cliente,\n\n"
            "Gracias por contactarnos. Su consulta ha sido registrada y asignada a nuestro equipo de "
            "Cuenta y Soporte General.\n\n"
            "Uno de nuestros agentes revisará su caso y le brindará la asistencia necesaria en un "
            "plazo máximo de 24 horas.\n\n"
            "Atentamente,\nAtención al Cliente | HelpDesk AI"
        ),
    },
}

# Cargar recursos
try:
    modelo = cargar_modelo()
    tokenizer_cfg, metadata = cargar_configuracion()
    vocabulario = tokenizer_cfg["vocabulario"]
    max_length = tokenizer_cfg["max_length"]
    clases = tokenizer_cfg["clases"]
except Exception as e:
    st.error(f"Error al cargar el modelo o la configuración: {e}")
    st.stop()

# ---------------------------------------------------------
# 4. Barra lateral con información del modelo
# ---------------------------------------------------------
with st.sidebar:
    st.title("🎧 HelpDesk AI")
    st.caption("Servicio Web de Enrutamiento Inteligente de Tickets (NLP)")
    st.divider()

    st.subheader("Información del Modelo")
    if metadata:
        st.write(f"**Dataset:** {metadata.get('dataset', {}).get('nombre', 'Banking77')}")
        st.write(f"**Registros:** {metadata.get('dataset', {}).get('registros_totales', 'N/A'):,}")
        acc = metadata.get("modelo", {}).get("accuracy_test", None)
        if acc is not None:
            st.metric("Exactitud en Prueba (Accuracy)", f"{acc * 100:.2f}%")
        st.write(f"**Epochs:** {metadata.get('modelo', {}).get('epochs_ejecutados', 'N/A')}")
        st.write(f"**Vocabulario:** {metadata.get('modelo', {}).get('vocab_size', len(vocabulario)):,} palabras")
    else:
        st.write("**Arquitectura:** Red Neuronal Keras (NLP)")
        st.write(f"**Departamentos:** {len(clases)}")

    st.divider()
    st.info(
        "💡 **Nota de idioma:** El modelo fue entrenado con el dataset real *Banking77* (en inglés). "
        "Para obtener la máxima precisión, ingresa los tickets de prueba en inglés."
    )

# ---------------------------------------------------------
# 5. Interfaz Principal
# ---------------------------------------------------------
st.title("🎧 HelpDesk AI: Enrutador Inteligente de Tickets")
st.markdown(
    "Ingresa un correo, queja o ticket de soporte. La red neuronal lo clasificará automáticamente "
    "en el departamento correspondiente, asignará su **prioridad**, definirá el **protocolo interno** "
    "y generará una **respuesta sugerida lista para enviar**."
)

# Inicializar estado del texto
if "ticket_input" not in st.session_state:
    st.session_state["ticket_input"] = ""

# Botones de ejemplos rápidos
st.markdown("**Ejemplos rápidos para probar:**")
col_ex1, col_ex2, col_ex3 = st.columns(3)

if col_ex1.button("🚨 Fraude / Tarjeta robada", use_container_width=True):
    st.session_state["ticket_input"] = (
        "My card was stolen yesterday and I see several transactions I did not authorize on my account!"
    )
if col_ex2.button("💳 Cobro duplicado / Reembolso", use_container_width=True):
    st.session_state["ticket_input"] = (
        "I was charged twice for my hotel booking and I need a refund of the extra fee as soon as possible."
    )
if col_ex3.button("💸 Transferencia pendiente", use_container_width=True):
    st.session_state["ticket_input"] = (
        "I sent a bank transfer to my friend two days ago and the money still has not arrived in his account."
    )

# Área de texto del ticket
ticket_usuario = st.text_area(
    "Contenido del ticket o correo del cliente:",
    key="ticket_input",
    height=130,
    placeholder="Ejemplo: My contactless card is not working at the store and my payment was declined..."
)

analizar = st.button("🚀 Clasificar y Enrutar Ticket", type="primary")

# ---------------------------------------------------------
# 6. Inferencia y Resultados
# ---------------------------------------------------------
if analizar:
    texto_limpio = limpiar_texto(ticket_usuario)

    if not texto_limpio:
        st.warning("Por favor, ingresa el texto de un ticket antes de analizar.")
    else:
        secuencia = textos_a_secuencias([texto_limpio], vocabulario, max_length)
        probabilidades = modelo.predict(secuencia, verbose=0)[0]

        idx_pred = int(np.argmax(probabilidades))
        departamento_pred = clases[idx_pred]
        confianza = float(probabilidades[idx_pred] * 100)

        protocolo = PROTOCOLOS_DEPARTAMENTO.get(
            departamento_pred,
            PROTOCOLOS_DEPARTAMENTO["Cuenta y Soporte General"]
        )

        st.divider()
        st.subheader("Resultado del Enrutamiento")

        # Métricas clave
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Departamento Asignado", departamento_pred)
        m2.metric("Confianza del Modelo", f"{confianza:.1f}%")
        m3.metric("Prioridad", protocolo["prioridad"])
        m4.metric("SLA Objetivo", protocolo["sla"])

        st.markdown("---")

        # Columnas de detalle: Acción + Respuesta sugerida vs Probabilidades
        col_izq, col_der = st.columns([1.3, 1])

        with col_izq:
            st.markdown("#### 📋 Protocolo de Enrutamiento Interno")
            st.info(f"**Cola de destino:** `{protocolo['cola']}`\n\n**Acción sugerida:** {protocolo['accion']}")

            st.markdown("#### ✉️ Respuesta Sugerida (Lista para enviar)")
            st.text_area(
                "Puedes editar o copiar directamente esta respuesta para enviarla al cliente:",
                value=protocolo["respuesta"],
                height=220
            )

        with col_der:
            st.markdown("#### 📊 Distribución de Probabilidades")
            df_probs = pd.DataFrame({
                "Departamento": clases,
                "Probabilidad (%)": [round(float(p) * 100, 2) for p in probabilidades]
            }).sort_values(by="Probabilidad (%)", ascending=False)

            st.bar_chart(df_probs.set_index("Departamento"))
            st.dataframe(df_probs, hide_index=True, use_container_width=True)