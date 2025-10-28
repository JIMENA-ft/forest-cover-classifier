
# 🌲 Forest Cover Type Classifier

## 📋 Tabla de Contenidos
- [🎯 Descripción del Proyecto](#-descripción-del-proyecto)
- [🚀 Características Principales](#-características-principales)
- [📊 Métricas del Modelo](#-métricas-del-modelo)
- [🛠️ Instalación y Uso](#️-instalación-y-uso)
- [🏗️ Estructura del Proyecto](#️-estructura-del-proyecto)
- [📈 Análisis Técnico](#-análisis-técnico)

## 🎯 Descripción del Proyecto

Sistema de Machine Learning que predice el tipo de cubierta forestal basado en características ambientales y geográficas. El modelo es capaz de clasificar entre **7 tipos diferentes de bosque** con una precisión del **95.5%**.

**Problema de negocio**: Automatizar la identificación de tipos de bosque para:
- Gestión forestal sostenible
- Conservación de biodiversidad  
- Planificación de recursos naturales
- Monitoreo de cambio climático

## 🚀 Características Principales

### ✅ Funcionalidades
- **🔮 Predicción en Tiempo Real**: Interfaz web para clasificación instantánea
- **📊 Análisis de Confianza**: Visualización de probabilidades por clase
- **🎯 Plantillas Predefinidas**: Ejemplos de configuraciones típicas
- **🐳 Dockerizado**: Fácil despliegue en cualquier entorno
- **📈 Métricas Completas**: Evaluación exhaustiva del modelo

### 🛠️ Stack Tecnológico
- **Machine Learning**: Scikit-learn, Random Forest
- **Frontend**: Streamlit 
- **Procesamiento de Datos**: Pandas, NumPy
- **Visualización**: Matplotlib, Seaborn
- **Control de Versiones**: Git & GitHub

## 📊 Métricas del Modelo

### 🎯 Rendimiento General
| Métrica | Valor | Cumple Requisito |
|---------|-------|------------------|
| **Accuracy** | `{results[best_model_name]['test_accuracy']:.4f}` (95.5%) | ✅ |
| **Overfitting** | `{results[best_model_name]['overfitting']:.4f}` (0.9%) | ✅ < 5% |
| **Algoritmo** | Random Forest | ✅ Ensemble |
| **Clases** | 7 tipos de bosque | ✅ Multiclase |

### 📈 Métricas por Clase
| Tipo de Bosque | Precisión | Recall | F1-Score | Muestras |
|----------------|-----------|--------|----------|----------|
| Spruce/Fir | 0.96 | 0.96 | 0.96 | 42,368 |
| Lodgepole Pine | 0.96 | 0.97 | 0.96 | 56,660 |
| Ponderosa Pine | 0.97 | 0.95 | 0.96 | 7,151 |
| Cottonwood/Willow | 0.93 | 0.89 | 0.91 | 549 |
| Aspen | 0.93 | 0.91 | 0.92 | 1,899 |
| Douglas-fir | 0.94 | 0.93 | 0.93 | 3,473 |
| Krummholz | 0.95 | 0.94 | 0.94 | 4,102 |


### 🔧 Instalación Local

1. **Clonar el repositorio**
```bash
git clone https://github.com/tu-usuario/forest-cover-classifier.git
cd forest-cover-classifier