from flask import Flask, request, jsonify
from PIL import Image, ImageOps
import tensorflow as tf
import numpy as np
import pytesseract
import os
import io
import base64

app = Flask(__name__)

# Carregar modelo treinado
MODEL_PATH = "meme_classifier_final.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Configurações
IMG_SIZE = (224, 224)

print("🚀 Sistema de Classificação de Memes Carregado!")

def corrigir_modo_imagem(imagem):
    """Corrige o modo da imagem para compatibilidade"""
    if imagem.mode in ['P', 'RGBA', 'LA']:
        # Converter para RGB
        if imagem.mode in ['RGBA', 'LA']:
            # Criar fundo branco para imagens com transparência
            background = Image.new('RGB', imagem.size, (255, 255, 255))
            background.paste(imagem, mask=imagem.split()[-1])
            imagem = background
        else:
            imagem = imagem.convert('RGB')
    return imagem

def preprocessar_imagem(imagem):
    """Pré-processa a imagem para o modelo"""
    imagem = corrigir_modo_imagem(imagem)
    imagem = imagem.resize(IMG_SIZE)
    img_array = np.array(imagem) / 255.0
    return img_array

def extrair_caracteristicas_texto(imagem):
    """Extrai características textuais usando OCR"""
    try:
        imagem_ocr = corrigir_modo_imagem(imagem)
        texto = pytesseract.image_to_string(imagem_ocr, lang='por+eng')
        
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
        print(f"⚠️ Erro no OCR: {e}")
        return [0, 0, 0, 0, 0, 0, 0], ""

def classificar_meme(imagem):
    """Classifica se o meme é original ou manipulado"""
    try:
        img_array = preprocessar_imagem(imagem)
        img_array = np.expand_dims(img_array, axis=0)
        
        features_texto, texto_extraido = extrair_caracteristicas_texto(imagem)
        features_texto = np.array([features_texto])
        
        probabilidade = model.predict([img_array, features_texto], verbose=0)[0][0]
        
        if probabilidade > 0.5:
            resultado = "MANIPULADO"
            confianca = probabilidade
            cor = "danger"
        else:
            resultado = "ORIGINAL"
            confianca = 1 - probabilidade
            cor = "success"
        
        return {
            'resultado': resultado,
            'confianca': float(confianca),
            'probabilidade_manipulado': float(probabilidade),
            'texto_extraido': texto_extraido,
            'cor': cor,
            'features_texto': {
                'comprimento_texto': int(features_texto[0][0]),
                'tem_texto': bool(features_texto[0][1]),
                'num_palavras': int(features_texto[0][2]),
                'tem_interrogacao': bool(features_texto[0][3]),
                'tem_exclamacao': bool(features_texto[0][4])
            }
        }
        
    except Exception as e:
        return {'erro': f"Erro na classificação: {str(e)}"}

def imagem_para_base64(imagem):
    """Converte imagem para base64 para exibição no HTML"""
    try:
        # Corrigir modo da imagem primeiro
        imagem_corrigida = corrigir_modo_imagem(imagem)
        
        # Redimensionar para preview (mantém proporção)
        largura, altura = imagem_corrigida.size
        if largura > 400 or altura > 400:
            if largura > altura:
                nova_largura = 400
                nova_altura = int((altura / largura) * 400)
            else:
                nova_altura = 400
                nova_largura = int((largura / altura) * 400)
            imagem_corrigida = imagem_corrigida.resize((nova_largura, nova_altura), Image.Resampling.LANCZOS)
        
        buffered = io.BytesIO()
        imagem_corrigida.save(buffered, format="JPEG", quality=85)
        img_str = base64.b64encode(buffered.getvalue()).decode()
        return f"data:image/jpeg;base64,{img_str}"
    except Exception as e:
        print(f"❌ Erro ao converter imagem para base64: {e}")
        # Retornar uma imagem placeholder em caso de erro
        return "data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMjAwIiBoZWlnaHQ9IjIwMCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj48cmVjdCB3aWR0aD0iMTAwJSIgaGVpZ2h0PSIxMDAlIiBmaWxsPSIjZGRkIi8+PHRleHQgeD0iNTAlIiB5PSI1MCUiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIxNCIgZmlsbD0iIzk5OSIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZHk9Ii4zZW0iPkVycm8gY2FycmVnYW5kbyBpbWFnZW08L3RleHQ+PC9zdmc+"

# HTML como string
HTML_INDEX = '''
<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Detector de Memes Manipulados</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
    <style>
        .hero-section {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 60px 0;
            margin-bottom: 40px;
        }
        .upload-area {
            border: 3px dashed #007bff;
            border-radius: 15px;
            padding: 40px;
            text-align: center;
            background: #f8f9fa;
            cursor: pointer;
            transition: all 0.3s;
        }
        .upload-area:hover {
            background: #e9ecef;
            border-color: #0056b3;
        }
        .upload-area.dragover {
            background: #d4edda;
            border-color: #28a745;
        }
        .result-card {
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
            margin-top: 30px;
        }
        .confidence-bar {
            height: 25px;
            border-radius: 12px;
            overflow: hidden;
        }
        .meme-preview {
            max-width: 300px;
            max-height: 300px;
            border-radius: 10px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        .feature-badge {
            margin: 2px;
            font-size: 0.8em;
        }
        .loading-text {
            font-size: 1.1em;
            color: #666;
        }
    </style>
</head>
<body>
    <div class="hero-section">
        <div class="container">
            <div class="row">
                <div class="col-lg-8 mx-auto text-center">
                    <h1 class="display-4 mb-4">🔍 Detector de Memes Manipulados</h1>
                    <p class="lead mb-4">IA treinada para identificar memes adulterados</p>
                    <div class="row">
                        <div class="col-md-3">
                            <div class="text-center">
                                <h3 class="text-warning">70%</h3>
                                <small>Acurácia</small>
                            </div>
                        </div>
                        <div class="col-md-3">
                            <div class="text-center">
                                <h3 class="text-info">80%</h3>
                                <small>Recall</small>
                            </div>
                        </div>
                        <div class="col-md-3">
                            <div class="text-center">
                                <h3 class="text-success">67%</h3>
                                <small>Precisão</small>
                            </div>
                        </div>
                        <div class="col-md-3">
                            <div class="text-center">
                                <h3 class="text-primary">77%</h3>
                                <small>AUC</small>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <div class="container">
        <div class="row justify-content-center">
            <div class="col-lg-8">
                <div class="upload-area" id="uploadArea">
                    <i class="fas fa-cloud-upload-alt fa-3x mb-3 text-primary"></i>
                    <h4>Arraste e solte seu meme aqui</h4>
                    <p class="text-muted">ou clique para selecionar um arquivo</p>
                    <p class="small text-muted">Formatos suportados: JPG, PNG, JPEG, GIF</p>
                    <input type="file" id="fileInput" accept="image/*" style="display: none;">
                    <button class="btn btn-primary btn-lg mt-3" onclick="document.getElementById('fileInput').click()">
                        <i class="fas fa-folder-open me-2"></i>Selecionar Arquivo
                    </button>
                </div>
            </div>
        </div>

        <div class="row justify-content-center mt-4" id="loadingSection" style="display: none;">
            <div class="col-lg-6 text-center">
                <div class="spinner-border text-primary mb-3" style="width: 3rem; height: 3rem;" role="status">
                    <span class="visually-hidden">Processando...</span>
                </div>
                <p class="loading-text">
                    <i class="fas fa-cog fa-spin me-2"></i>
                    Analisando imagem...<br>
                    <small>Extraindo texto e analisando padrões visuais</small>
                </p>
            </div>
        </div>

        <div class="row justify-content-center mt-4">
            <div class="col-lg-10">
                <div class="result-card card" id="resultSection" style="display: none;">
                    <div class="card-body">
                        <div class="row">
                            <div class="col-md-5 text-center">
                                <img id="memePreview" class="meme-preview mb-3">
                                <h4 id="resultTitle" class="mb-3"></h4>
                                <div class="confidence-bar bg-light mb-2">
                                    <div id="confidenceBar" class="h-100"></div>
                                </div>
                                <p id="confidenceText" class="small text-muted mb-0"></p>
                                <p class="text-muted small mt-1">
                                    <i class="fas fa-info-circle me-1"></i>
                                    Probabilidade: <span id="manipulationProb"></span>
                                </p>
                            </div>
                            
                            <div class="col-md-7">
                                <h5 class="mb-4">📋 Análise Detalhada</h5>
                                
                                <div class="mb-4">
                                    <h6>📝 Texto Identificado:</h6>
                                    <div class="card bg-light">
                                        <div class="card-body p-3">
                                            <p id="extractedText" class="mb-0 font-monospace small"></p>
                                        </div>
                                    </div>
                                    <small class="text-muted" id="textStats"></small>
                                </div>
                                
                                <div class="mb-4">
                                    <h6>🔍 Características do Texto:</h6>
                                    <div id="textFeatures" class="mb-3"></div>
                                </div>

                                
                                    
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <div class="row mt-5">
            <div class="col-lg-10 mx-auto">
                <div class="card">
                    <div class="card-body">
                        <h5 class="card-title"><i class="fas fa-robot me-2"></i>Sobre a IA</h5>
                        <p>Este sistema combina múltiplas tecnologias:</p>
                        <div class="row">
                            <div class="col-md-6">
                                <ul class="list-unstyled">
                                    <li><i class="fas fa-eye text-primary me-2"></i><strong>Visão Computacional</strong> - MobileNetV2</li>
                                    <li><i class="fas fa-text-height text-success me-2"></i><strong>OCR</strong> - Tesseract</li>
                                </ul>
                            </div>
                            <div class="col-md-6">
                                <ul class="list-unstyled">
                                    <li><i class="fas fa-brain text-warning me-2"></i><strong>Deep Learning</strong> - TensorFlow</li>
                                    <li><i class="fas fa-code text-info me-2"></i><strong>Web Framework</strong> - Flask</li>
                                </ul>
                            </div>
                        </div>
                        <p class="mt-3 mb-0">
                            
                        </p>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <footer class="bg-dark text-light py-4 mt-5">
        <div class="container text-center">
            <p class="mb-0">
                <i class="fas fa-graduation-cap me-2"></i>
                Projeto de Classificação de Memes - UNDB 4.0 Visão Computacional/PBL
            </p>
        </div>
    </footer>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/js/bootstrap.bundle.min.js"></script>
    <script>
        const fileInput = document.getElementById('fileInput');
        const uploadArea = document.getElementById('uploadArea');
        const loadingSection = document.getElementById('loadingSection');
        const resultSection = document.getElementById('resultSection');
        const memePreview = document.getElementById('memePreview');
        const resultTitle = document.getElementById('resultTitle');
        const confidenceBar = document.getElementById('confidenceBar');
        const confidenceText = document.getElementById('confidenceText');
        const extractedText = document.getElementById('extractedText');
        const textFeatures = document.getElementById('textFeatures');
        const manipulationProb = document.getElementById('manipulationProb');
        const textStats = document.getElementById('textStats');

        // Drag and Drop
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });

        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });

        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            if (e.dataTransfer.files.length) {
                handleFile(e.dataTransfer.files[0]);
            }
        });

        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length) {
                handleFile(e.target.files[0]);
            }
        });

        function handleFile(file) {
            if (!file.type.startsWith('image/')) {
                alert('❌ Por favor, selecione uma imagem válida (JPG, PNG, JPEG, GIF).');
                return;
            }

            // Validar tamanho do arquivo (max 10MB)
            if (file.size > 10 * 1024 * 1024) {
                alert('❌ Arquivo muito grande. Por favor, selecione uma imagem menor que 10MB.');
                return;
            }

            loadingSection.style.display = 'block';
            resultSection.style.display = 'none';

            const formData = new FormData();
            formData.append('file', file);

            fetch('/classificar', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                loadingSection.style.display = 'none';
                displayResults(data);
            })
            .catch(error => {
                loadingSection.style.display = 'none';
                alert('❌ Erro ao processar imagem: ' + error);
                console.error('Erro:', error);
            });
        }

        function displayResults(data) {
            if (data.erro) {
                alert('❌ ' + data.erro);
                return;
            }

            // Atualizar preview da imagem
            if (data.imagem_base64) {
                memePreview.src = data.imagem_base64;
                memePreview.onerror = function() {
                    this.src = 'data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMjAwIiBoZWlnaHQ9IjIwMCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj48cmVjdCB3aWR0aD0iMTAwJSIgaGVpZ2h0PSIxMDAlIiBmaWxsPSIjZGRkIi8+PHRleHQgeD0iNTAlIiB5PSI1MCUiIGZvbnQtZmFtaWx5PSJBcmlhbCIgZm9udC1zaXplPSIxNCIgZmlsbD0iIzk5OSIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZHk9Ii4zZW0iPkltYWdlbSBuw6NvIGNhcnJlZ2FkYTwvdGV4dD48L3N2Zz4=';
                };
            }
            
            // Resultado principal
            resultTitle.textContent = data.resultado;
            resultTitle.className = `text-${data.cor} mb-3`;

            // Barra de confiança
            const confidencePercent = (data.confianca * 100).toFixed(1);
            confidenceBar.style.width = `${confidencePercent}%`;
            confidenceBar.className = `h-100 bg-${data.cor}`;
            confidenceText.textContent = `${confidencePercent}% de confiança na classificação`;

            // Probabilidade de manipulação
            manipulationProb.textContent = (data.probabilidade_manipulado * 100).toFixed(1) + '%';

            // Texto extraído
            const texto = data.texto_extraido.trim();
            if (texto) {
                extractedText.textContent = texto;
                const palavras = texto.split(/\s+/).length;
                const caracteres = texto.length;
                textStats.textContent = `${palavras} palavras, ${caracteres} caracteres`;
            } else {
                extractedText.textContent = 'Nenhum texto identificado na imagem';
                extractedText.className = 'mb-0 font-monospace small text-muted';
                textStats.textContent = 'OCR não detectou texto';
            }

            // Características do texto
            const features = data.features_texto;
            let featuresHTML = '<div class="d-flex flex-wrap gap-2">';
            
            if (features.tem_texto) {
                featuresHTML += '<span class="badge bg-success feature-badge"><i class="fas fa-font me-1"></i>Contém texto</span>';
            }
            if (features.comprimento_texto > 0) {
                featuresHTML += `<span class="badge bg-info feature-badge">${features.comprimento_texto} caracteres</span>`;
            }
            if (features.num_palavras > 0) {
                featuresHTML += `<span class="badge bg-primary feature-badge">${features.num_palavras} palavras</span>`;
            }
            if (features.tem_interrogacao) {
                featuresHTML += '<span class="badge bg-warning feature-badge"><i class="fas fa-question me-1"></i>Pergunta</span>';
            }
            if (features.tem_exclamacao) {
                featuresHTML += '<span class="badge bg-danger feature-badge"><i class="fas fa-exclamation me-1"></i>Exclamação</span>';
            }
            
            featuresHTML += '</div>';
            textFeatures.innerHTML = featuresHTML;

            // Mostrar resultados com animação
            resultSection.style.display = 'block';
            resultSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return HTML_INDEX

@app.route('/classificar', methods=['POST'])
def classificar():
    try:
        if 'file' not in request.files:
            return jsonify({'erro': 'Nenhum arquivo enviado'})
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'erro': 'Nenhum arquivo selecionado'})
        
        if not file.content_type.startswith('image/'):
            return jsonify({'erro': 'Por favor, envie uma imagem'})
        
        # Validar tamanho do arquivo
        file.seek(0, 2)  # Ir para o final do arquivo
        file_size = file.tell()
        file.seek(0)  # Voltar para o início
        
        if file_size > 10 * 1024 * 1024:  # 10MB
            return jsonify({'erro': 'Arquivo muito grande. Tamanho máximo: 10MB'})
        
        imagem = Image.open(file.stream)
        
        resultado = classificar_meme(imagem)
        
        if 'erro' in resultado:
            return jsonify(resultado)
        
        resultado['imagem_base64'] = imagem_para_base64(imagem)
        
        return jsonify(resultado)
        
    except Exception as e:
        print(f"❌ Erro no servidor: {e}")
        return jsonify({'erro': f'Erro no processamento: {str(e)}'})

if __name__ == '__main__':
    print("🌐 Iniciando servidor web...")
    print("📱 Acesse: http://localhost:5000")
    print("⚡ Sistema pronto para classificar memes!")
    app.run(debug=True, host='0.0.0.0', port=5000)