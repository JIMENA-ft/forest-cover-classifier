# CELDA 35 MEJORADA: STREAMLIT CON MÁS CONFIANZA

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import glob
 

# Configuración de la página
st.set_page_config(
    page_title="Clasificador de Tipos de Bosque",
    page_icon="🌲",
    layout="wide"
)

# Título principal
st.title("🌲 Clasificador de Tipos de Bosque")
st.markdown("""
**Sistema de Machine Learning para predecir el tipo de cubierta forestal**  
*Accuracy: 95.5% - Overfitting: 0.9%*
""")

# Mapeo de clases
cover_type_names = {
    1: "Spruce/Fir (Abeto/Pícea)",
    2: "Lodgepole Pine (Pino Contorta)", 
    3: "Ponderosa Pine (Pino Ponderosa)",
    4: "Cottonwood/Willow (Álamo/Sauce)",
    5: "Aspen (Álamo Temblón)",
    6: "Douglas-fir (Abeto Douglas)", 
    7: "Krummholz (Vegetación alpina)"
}

@st.cache_resource
def load_model():
    """Cargar el modelo entrenado más reciente desde outputs/models."""
    try:
        models_dir = Path("outputs/models")
        if not models_dir.exists():
            return None

        candidates = []
        patterns = [
            str(models_dir / "deployment_pipeline*.pkl"),
            str(models_dir / "best_model*.pkl"),
            str(models_dir / "*.pkl"),
        ]
        for pat in patterns:
            candidates.extend(glob.glob(pat))

        if not candidates:
            return None

        latest = max(candidates, key=lambda p: Path(p).stat().st_mtime)
        pipeline = joblib.load(latest)
        return pipeline
    except Exception as e:
        st.error(f"Error cargando el modelo: {e}")
        return None

def main():
    # Cargar modelo
    pipeline = load_model()
    
    if pipeline is None:
        st.error("No se pudo cargar el modelo. Verifica que el archivo exista.")
        return

    # SIDEBAR CON PLANTILLAS
    st.sidebar.header("🎯 Plantillas Rápidas")
    
    template = st.sidebar.selectbox(
        "Usar plantilla de ejemplo:",
        ["Personalizado", "🌲 Spruce/Fir", "🌲 Lodgepole Pine", "⛰️ Zona Alpina"]
    )
    
    # Valores por defecto según plantilla
    if template == "🌲 Spruce/Fir":
        default_vals = {'elevation': 3000, 'slope': 12, 'horz_road': 2500, 
                       'wilderness': "Area 0", 'soil': "Soil_10"}
    elif template == "🌲 Lodgepole Pine":
        default_vals = {'elevation': 2800, 'slope': 15, 'horz_road': 1800, 
                       'wilderness': "Area 2", 'soil': "Soil_29"}
    elif template == "⛰️ Zona Alpina":
        default_vals = {'elevation': 3500, 'slope': 25, 'horz_road': 4000, 
                       'wilderness': "Area 3", 'soil': "Soil_38"}
    else:
        default_vals = {'elevation': 2959, 'slope': 14, 'horz_road': 2350, 
                       'wilderness': "Area 0", 'soil': "Soil_10"}
    
    if template != "Personalizado":
        st.sidebar.success(f"Plantilla '{template}' cargada")

    # MAIN CONTENT - INPUTS MEJORADOS
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📍 Características Geográficas")
        elevation = st.slider("Elevación (metros)", 1800, 4000, default_vals['elevation'],
                             help="Valor típico: 2,800-3,100 metros")
        aspect = st.slider("Orientación (grados)", 0, 360, 156,
                          help="Valor típico: 100-200 grados")
        slope = st.slider("Pendiente (grados)", 0, 60, default_vals['slope'],
                         help="Valor típico: 10-20 grados")
        
        st.subheader("💧 Distancias a Hidrología")
        horz_hydro = st.slider("Distancia horizontal a agua (m)", 0, 1400, 269,
                              help="Valor típico: 150-400 metros")
        vert_hydro = st.slider("Distancia vertical a agua (m)", -200, 600, 0,
                              help="Valor típico: 0-100 metros (0 = mismo nivel)")
    
    with col2:
        st.subheader("🛣️ Distancias a Infraestructura")
        horz_road = st.slider("Distancia a carreteras (m)", 0, 7000, default_vals['horz_road'],
                             help="Valor típico: 1,500-3,000 metros")
        horz_fire = st.slider("Distancia a puntos de fuego (m)", 0, 7000, 1980,
                             help="Valor típico: 1,500-3,000 metros")
        
        st.subheader("🌞 Sombreado")
        hillshade_9am = st.slider("Hillshade 9am", 0, 255, 212,
                                 help="Valor típico: 190-230")
        hillshade_noon = st.slider("Hillshade mediodía", 0, 255, 223,
                                  help="Valor típico: 210-240")
        hillshade_3pm = st.slider("Hillshade 3pm", 0, 255, 143,
                                 help="Valor típico: 120-160")
    
    # WILDERNESS AREA MEJORADA
    st.subheader("🏞️ Área Wilderness")
    wilderness_info = {
        "Area 0": "44.9% de muestras - Todas las clases",
        "Area 1": "5.1% de muestras - Principalmente clases 1,2", 
        "Area 2": "43.6% de muestras - Todas las clases",
        "Area 3": "6.4% de muestras - Principalmente clases 1,2,7"
    }
    
    wilderness_area = st.radio(
        "Selecciona el tipo de área wilderness:",
        options=list(wilderness_info.keys()),
        index=list(wilderness_info.keys()).index(default_vals['wilderness']),
        format_func=lambda x: f"{{x}} ({{wilderness_info[x]}})"
    )
    
    # SOIL TYPES MEJORADOS
    st.subheader("🌱 Tipo de Suelo (Soil Type)")
    common_soils = {
        'Soil_10': 'Tipo 10 - Más común (29% de muestras)',
        'Soil_29': 'Tipo 29 - Segundo más común (12% de muestras)', 
        'Soil_38': 'Tipo 38 - Tercero más común (9% de muestras)',
        'Soil_32': 'Tipo 32 - Cuarto más común (7% de muestras)',
        'Soil_22': 'Tipo 22 - Quinto más común (6% de muestras)'
    }
    
    selected_soil = st.selectbox(
        "Selecciona el tipo de suelo predominante:",
        options=list(common_soils.keys()),
        index=list(common_soils.keys()).index(default_vals['soil']),
        format_func=lambda x: common_soils[x]
    )
    
    # Botón de predicción MEJORADO
    if st.button("🎯 Predecir Tipo de Bosque", type="primary", use_container_width=True):
        with st.spinner("Analizando características del terreno..."):
            try:
                # Preparar datos de entrada MEJORADOS
                input_data = {
                    'Elevation': elevation,
                    'Aspect': aspect,
                    'Slope': slope,
                    'Horizontal_Distance_To_Hydrology': horz_hydro,
                    'Vertical_Distance_To_Hydrology': vert_hydro,
                    'Horizontal_Distance_To_Roadways': horz_road,
                    'Horizontal_Distance_To_Fire_Points': horz_fire,
                    'Hillshade_9am': hillshade_9am,
                    'Hillshade_Noon': hillshade_noon,
                    'Hillshade_3pm': hillshade_3pm,
                    'Wilderness_Area_0': 1 if wilderness_area == "Area 0" else 0,
                    'Wilderness_Area_1': 1 if wilderness_area == "Area 1" else 0,
                    'Wilderness_Area_2': 1 if wilderness_area == "Area 2" else 0,
                    'Wilderness_Area_3': 1 if wilderness_area == "Area 3" else 0
                }
                
                # Soil types MEJORADO - usar mapping correcto
                soil_mapping = {
                    'Soil_10': 'Soil_Type_10',
                    'Soil_29': 'Soil_Type_29', 
                    'Soil_38': 'Soil_Type_38',
                    'Soil_32': 'Soil_Type_32',
                    'Soil_22': 'Soil_Type_22'
                }
                
                # Inicializar todos los soil types en 0
                for i in range(40):
                    col_name = f'Soil_Type_{i}'
                    input_data[col_name] = 0
                
                # Activar solo el soil type seleccionado
                selected_soil_col = soil_mapping[selected_soil]
                input_data[selected_soil_col] = 1
                
                # Convertir a DataFrame
                input_df = pd.DataFrame([input_data])
                
                # Reordenar columnas si fuera necesario según el pipeline (no requerido si el pipeline maneja orden)
                
                # Hacer predicción
                prediction = pipeline.predict(input_df)[0]
                probabilities = pipeline.predict_proba(input_df)[0]
                max_probability = np.max(probabilities)
                
                # MOSTRAR RESULTADOS MEJORADOS
                st.success("🎉 **Predicción completada**")
                
                # Crear métricas
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        label="**Tipo de Bosque Predicho**",
                        value=cover_type_names[prediction]
                    )
                
                with col2:
                    # Color según confianza
                    confidence_color = "🟢" if max_probability > 0.7 else "🟡" if max_probability > 0.5 else "🟠"
                    st.metric(
                        label="**Confianza de la Predicción**",
                        value=f"{max_probability*100:.1f}%",
                        delta=f"{confidence_color} {'Alta' if max_probability > 0.7 else 'Media' if max_probability > 0.5 else 'Baja'} confianza"
                    )
                
                with col3:
                    second_best_idx = np.argsort(probabilities)[-2]
                    second_best_prob = probabilities[second_best_idx]
                    st.metric(
                        label="**Segunda opción**",
                        value=cover_type_names[second_best_idx + 1],
                        delta=f"{second_best_prob*100:.1f}%"
                    )
                
                # BAR CHART de probabilidades
                st.subheader("📊 Probabilidades por Tipo de Bosque")
                prob_df = pd.DataFrame({
                    'Tipo de Bosque': [cover_type_names[i] for i in range(1, 8)],
                    'Probabilidad': probabilities
                }).sort_values('Probabilidad', ascending=False)
                
                # Bar chart coloreado
                for _, row in prob_df.iterrows():
                    prob_pct = row['Probabilidad'] * 100
                    color = "green" if prob_pct > 50 else "orange" if prob_pct > 25 else "red"
                    st.write(f"{row['Tipo de Bosque']}: {prob_pct:.1f}%")
                    st.progress(float(row['Probabilidad']))
                
                # CONSEJOS PARA MEJORAR CONFIANZA
                if max_probability < 0.6:
                    st.warning("💡 **Consejo**: La confianza es baja. Intenta:")
                    st.info("""
                    - Usar una plantilla predefinida del sidebar
                    - Ajustar elevación y pendiente a valores típicos
                    - Verificar que las combinaciones de Wilderness Area y Soil Type sean realistas
                    """)
                    
            except Exception as e:
                st.error(f"Error en la predicción: {e}")
                st.info("💡 Verifica que todos los parámetros estén en rangos realistas")

    # INFO DEL MODELO EN SIDEBAR
    st.sidebar.markdown("---")
    st.sidebar.subheader("ℹ️ Acerca del Modelo")
    st.sidebar.write("**Algoritmo:** Random Forest")
    st.sidebar.write("**Accuracy:** 95.5%")
    st.sidebar.write("**Entrenado con:** 581,012 muestras")
    st.sidebar.write("**Overfitting:** 0.9% ✅")

if __name__ == "__main__":
    main()


