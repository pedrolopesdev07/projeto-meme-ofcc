import tensorflow as tf
import pandas as pd
import numpy as np
import os
import cv2
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_curve, auc
from sklearn.utils import class_weight
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import pytesseract
from tensorflow.keras import layers, models
import json
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Configurações
DATASET_PATH = r"C:\Users\Lopes\Desktop\projeto meme\memotion_dataset_7k"
ORIGINAL_IMAGES_PATH = os.path.join(DATASET_PATH, "images")
MANIPULATED_IMAGES_PATH = os.path.join(DATASET_PATH, "imagens_manipuladas")
MODEL_SAVE_PATH = "meme_classifier_final.h5"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 30

print("🚀 INICIANDO TREINAMENTO: Originais vs Manipuladas")

def carregar_dataset_balanceado():
    """Carrega imagens originais e manipuladas de forma balanceada"""
    print("📊 Carregando dataset balanceado...")
    
    # Imagens originais (label 0)
    originais = [f for f in os.listdir(ORIGINAL_IMAGES_PATH) 
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    # Imagens manipuladas (label 1)
    manipuladas = [f for f in os.listdir(MANIPULATED_IMAGES_PATH) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    print(f"📸 Originais: {len(originais)} | Manipuladas: {len(manipuladas)}")
    
    # Balancear dataset (usar mesmo número de cada classe)
    min_count = min(len(originais), len(manipuladas))
    originais = originais[:min_count]
    manipuladas = manipuladas[:min_count]
    
    print(f"⚖️ Dataset balanceado: {min_count} de cada classe")
    
    # Criar arrays de dados
    image_paths = []
    labels = []
    
    # Adicionar originais
    for img_name in originais:
        image_paths.append(os.path.join(ORIGINAL_IMAGES_PATH, img_name))
        labels.append(0)  # Original
    
    # Adicionar manipuladas
    for img_name in manipuladas:
        image_paths.append(os.path.join(MANIPULATED_IMAGES_PATH, img_name))
        labels.append(1)  # Manipulada
    
    return image_paths, labels

def preprocessar_imagem(image_path):
    """Pré-processa a imagem para o modelo"""
    try:
        img = Image.open(image_path)
        
        # Converter para RGB se necessário
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        img = img.resize(IMG_SIZE)
        img_array = np.array(img) / 255.0  # Normalizar
        
        return img_array
    except Exception as e:
        print(f"❌ Erro ao processar {image_path}: {e}")
        return None

def extrair_caracteristicas_texto(image_path):
    """Extrai características textuais usando OCR"""
    try:
        img = Image.open(image_path)
        
        # Converter para RGB para melhor OCR
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Usar OCR para extrair texto
        texto = pytesseract.image_to_string(img, lang='por+eng')
        
        # Características textuais
        comprimento_texto = len(texto)
        tem_texto = 1 if comprimento_texto > 20 else 0
        num_palavras = len(texto.split())
        tem_interrogacao = 1 if '?' in texto else 0
        tem_exclamacao = 1 if '!' in texto else 0
        ratio_maiusculas = sum(1 for c in texto if c.isupper()) / max(1, len(texto))
        comprimento_medio_palavras = np.mean([len(p) for p in texto.split()]) if texto.split() else 0
        
        return [
            comprimento_texto, 
            tem_texto, 
            num_palavras, 
            tem_interrogacao, 
            tem_exclamacao, 
            ratio_maiusculas,
            comprimento_medio_palavras
        ], texto
        
    except Exception as e:
        # print(f"⚠️ OCR falhou em {image_path}: {e}")
        return [0, 0, 0, 0, 0, 0, 0], ""

def criar_modelo_multimodal():
    """Cria modelo multimodal (imagem + texto)"""
    print("🧠 Criando modelo multimodal...")
    
    # === ENTRADA DE IMAGEM ===
    input_imagem = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name='input_imagem')
    
    # CNN base (Transfer Learning)
    base_model = tf.keras.applications.MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
    )
    base_model.trainable = False  # Congelar inicialmente
    
    # Processar imagem
    x_imagem = base_model(input_imagem)
    x_imagem = layers.GlobalAveragePooling2D()(x_imagem)
    x_imagem = layers.Dense(256, activation='relu')(x_imagem)
    x_imagem = layers.BatchNormalization()(x_imagem)
    x_imagem = layers.Dropout(0.5)(x_imagem)
    
    # === ENTRADA DE TEXTO ===
    input_texto = tf.keras.Input(shape=(7,), name='input_texto')  # 7 características textuais
    
    x_texto = layers.Dense(64, activation='relu')(input_texto)
    x_texto = layers.BatchNormalization()(x_texto)
    x_texto = layers.Dropout(0.3)(x_texto)
    x_texto = layers.Dense(32, activation='relu')(x_texto)
    
    # === FUSÃO MULTIMODAL ===
    combinado = layers.concatenate([x_imagem, x_texto])
    
    # === CAMADAS FINAIS ===
    x = layers.Dense(128, activation='relu')(combinado)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation='relu')(x)
    
    # Saída
    output = layers.Dense(1, activation='sigmoid', name='output')(x)
    
    # Modelo final
    model = tf.keras.Model(
        inputs=[input_imagem, input_texto], 
        outputs=output
    )
    
    # Compilar
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            'precision',
            'recall',
            tf.keras.metrics.AUC(name='auc')
        ]
    )
    
    print("✅ Modelo multimodal criado com sucesso!")
    return model

def preparar_dados_treinamento():
    """Prepara todos os dados para treinamento"""
    print("🛠️ Preparando dados para treinamento...")
    
    # Carregar dataset
    image_paths, labels = carregar_dataset_balanceado()
    
    # Arrays para dados
    X_imagens = []
    X_texto = []
    y = []
    
    contador_sucesso = 0
    
    for i, caminho_imagem in enumerate(image_paths):
        # Processar imagem
        img_array = preprocessar_imagem(caminho_imagem)
        if img_array is None:
            continue
        
        # Extrair características de texto
        features_texto, _ = extrair_caracteristicas_texto(caminho_imagem)
        
        X_imagens.append(img_array)
        X_texto.append(features_texto)
        y.append(labels[i])
        
        contador_sucesso += 1
        
        if contador_sucesso % 100 == 0:
            print(f"✅ Processados {contador_sucesso} exemplos...")
    
    print(f"🎉 Dados preparados: {contador_sucesso} exemplos válidos")
    
    # Converter para numpy arrays
    X_imagens = np.array(X_imagens)
    X_texto = np.array(X_texto)
    y = np.array(y)
    
    return X_imagens, X_texto, y

def treinar_modelo():
    """Função principal de treinamento"""
    print("🎯 Iniciando treinamento do modelo...")
    
    # Preparar dados
    X_imagens, X_texto, y = preparar_dados_treinamento()
    
    if len(X_imagens) == 0:
        print("❌ Nenhum dado válido encontrado!")
        return None, None
    
    # Dividir em treino e teste
    (X_img_treino, X_img_teste, 
     X_texto_treino, X_texto_teste, 
     y_treino, y_teste) = train_test_split(
        X_imagens, X_texto, y, 
        test_size=0.2, 
        random_state=42, 
        stratify=y
    )
    
    # Dividir treino em treino/validação
    (X_img_treino, X_img_val, 
     X_texto_treino, X_texto_val, 
     y_treino, y_val) = train_test_split(
        X_img_treino, X_texto_treino, y_treino, 
        test_size=0.2, 
        random_state=42, 
        stratify=y_treino
    )
    
    print(f"📊 Divisão do dataset:")
    print(f"   🏋️ Treino: {len(X_img_treino)} exemplos")
    print(f"   📋 Validação: {len(X_img_val)} exemplos") 
    print(f"   🧪 Teste: {len(X_img_teste)} exemplos")
    print(f"   📈 Distribuição: Originais={np.sum(y==0)}, Manipuladas={np.sum(y==1)}")
    
    # Balanceamento de classes
    pesos_classes = class_weight.compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_treino),
        y=y_treino
    )
    pesos_dict = {i: peso for i, peso in enumerate(pesos_classes)}
    print(f"⚖️ Pesos das classes: {pesos_dict}")
    
    # Criar modelo
    model = criar_modelo_multimodal()
    
    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            patience=10,
            restore_best_weights=True,
            monitor='val_auc',
            mode='max'
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            factor=0.5,
            patience=5,
            min_lr=0.000001
        ),
        tf.keras.callbacks.ModelCheckpoint(
            'melhor_modelo.h5',
            save_best_only=True,
            monitor='val_auc',
            mode='max'
        )
    ]
    
    # Data augmentation
    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        fill_mode='nearest'
    )
    
    print("🔥 Iniciando treinamento...")
    
    # Treinar modelo
    history = model.fit(
        [X_img_treino, X_texto_treino],
        y_treino,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=([X_img_val, X_texto_val], y_val),
        callbacks=callbacks,
        class_weight=pesos_dict,
        verbose=1
    )
    
    # === AVALIAÇÃO ===
    print("📈 Avaliando modelo final...")
    
    # Previsões
    y_pred_proba = model.predict([X_img_teste, X_texto_teste])
    y_pred = (y_pred_proba > 0.5).astype(int).flatten()
    
    # Métricas
    print("\n" + "="*60)
    print("📊 RELATÓRIO DE CLASSIFICAÇÃO FINAL")
    print("="*60)
    print(classification_report(y_teste, y_pred, 
                               target_names=['Original', 'Manipulado']))
    
    # Métricas adicionais
    f1 = f1_score(y_teste, y_pred)
    precision, recall, _ = precision_recall_curve(y_teste, y_pred_proba)
    pr_auc = auc(recall, precision)
    
    print(f"🎯 F1-Score: {f1:.4f}")
    print(f"📊 AUC-PR: {pr_auc:.4f}")
    
    # Matriz de confusão
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    cm = confusion_matrix(y_teste, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Original', 'Manipulado'],
                yticklabels=['Original', 'Manipulado'])
    plt.title('Matriz de Confusão')
    plt.ylabel('Verdadeiro')
    plt.xlabel('Predito')
    
    # Gráfico de aprendizado - Acurácia
    plt.subplot(1, 3, 2)
    plt.plot(history.history['accuracy'], label='Treino', linewidth=2)
    plt.plot(history.history['val_accuracy'], label='Validação', linewidth=2)
    plt.title('Acurácia durante o Treinamento')
    plt.ylabel('Acurácia')
    plt.xlabel('Época')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Gráfico de aprendizado - Loss
    plt.subplot(1, 3, 3)
    plt.plot(history.history['loss'], label='Treino', linewidth=2)
    plt.plot(history.history['val_loss'], label='Validação', linewidth=2)
    plt.title('Loss durante o Treinamento')
    plt.ylabel('Loss')
    plt.xlabel('Época')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('resultados_treinamento.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Salvar modelo final
    model.save(MODEL_SAVE_PATH)
    print(f"💾 Modelo salvo em: {MODEL_SAVE_PATH}")
    
    # Salvar métricas detalhadas
    metrics = {
        'acuracia': float(history.history['val_accuracy'][-1]),
        'precisao': float(history.history['val_precision'][-1]),
        'recall': float(history.history['val_recall'][-1]),
        'auc': float(history.history['val_auc'][-1]),
        'f1_score': float(f1),
        'pr_auc': float(pr_auc),
        'amostras': {
            'treino': int(len(X_img_treino)),
            'validacao': int(len(X_img_val)),
            'teste': int(len(X_img_teste)),
            'total': int(len(X_imagens))
        },
        'distribuicao': {
            'originais': int(np.sum(y == 0)),
            'manipuladas': int(np.sum(y == 1))
        }
    }
    
    with open('metricas_finais.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    
    print("📄 Métricas salvas em: metricas_finais.json")
    
    return model, history, metrics

if __name__ == "__main__":
    print("🔧 INICIANDO PIPELINE DE TREINAMENTO COMPLETO")
    print("="*50)
    
    model, history, metrics = treinar_modelo()
    
    if model:
        print("\n🎉 TREINAMENTO CONCLUÍDO COM SUCESSO!")
        print("="*50)
        print(f"📊 RESULTADOS FINAIS:")
        print(f"   ✅ Acurácia: {metrics['acuracia']:.4f}")
        print(f"   ✅ Precisão: {metrics['precisao']:.4f}")
        print(f"   ✅ Recall: {metrics['recall']:.4f}") 
        print(f"   ✅ F1-Score: {metrics['f1_score']:.4f}")
        print(f"   ✅ AUC: {metrics['auc']:.4f}")
        print(f"   ✅ AUC-PR: {metrics['pr_auc']:.4f}")
        print(f"\n📈 ESTATÍSTICAS:")
        print(f"   🏋️ Amostras treino: {metrics['amostras']['treino']}")
        print(f"   📋 Amostras validação: {metrics['amostras']['validacao']}")
        print(f"   🧪 Amostras teste: {metrics['amostras']['teste']}")
        print(f"   📊 Distribuição: {metrics['distribuicao']['originais']} originais vs {metrics['distribuicao']['manipuladas']} manipuladas")
    else:
        print("❌ TREINAMENTO FALHOU!")