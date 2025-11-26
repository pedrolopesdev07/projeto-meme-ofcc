import os
import random
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance, ImageOps
import numpy as np

# Configurações
DATASET_PATH = r"C:\Users\Lopes\Desktop\projeto meme\memotion_dataset_7k"
ORIGINAL_IMAGES_PATH = os.path.join(DATASET_PATH, "images")
MANIPULATED_IMAGES_PATH = r"C:\Users\Lopes\Desktop\projeto meme\memotion_dataset_7k\imagens_manipuladas"

# Criar pasta se não existir
os.makedirs(MANIPULATED_IMAGES_PATH, exist_ok=True)

print("🎨 Criando imagens manipuladas (VERSÃO CORRIGIDA)...")

def corrigir_imagem(imagem):
    """Corrige problemas comuns em PNGs"""
    # Converter para RGB se necessário
    if imagem.mode in ('P', 'RGBA', 'LA'):
        # Criar fundo branco para imagens com transparência
        if imagem.mode in ('RGBA', 'LA'):
            background = Image.new('RGB', imagem.size, (255, 255, 255))
            background.paste(imagem, mask=imagem.split()[-1])  # Usar canal alpha como máscara
            imagem = background
        else:
            imagem = imagem.convert('RGB')
    
    return imagem

def verificar_tamanho_minimo(imagem, min_size=50):
    """Verifica se a imagem tem tamanho mínimo adequado"""
    width, height = imagem.size
    return width >= min_size and height >= min_size

def aplicar_manipulacao_1(imagem, nome_base):
    """Manipulação: Adicionar texto falso"""
    try:
        img = imagem.copy()
        img = corrigir_imagem(img)
        draw = ImageDraw.Draw(img)
        
        texto = random.choice(TEXTOS_FALSOS)
        
        # Usar fonte padrão se disponível
        try:
            font = ImageFont.truetype("arial.ttf", 30)
        except:
            try:
                font = ImageFont.truetype("Arial.ttf", 30)
            except:
                font = ImageFont.load_default()
        
        # Calcular posição segura (evitar bordas)
        width, height = img.size
        text_bbox = draw.textbbox((0, 0), texto, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        
        pos_x = random.randint(10, max(11, width - text_width - 10))
        pos_y = random.randint(10, max(11, height - text_height - 10))
        
        # Adicionar fundo ao texto para melhor legibilidade
        draw.rectangle([pos_x-5, pos_y-5, pos_x + text_width + 5, pos_y + text_height + 5], fill='black')
        
        # Adicionar texto
        draw.text((pos_x, pos_y), texto, fill='white', font=font)
        
        img.save(os.path.join(MANIPULATED_IMAGES_PATH, f"{nome_base}_texto.jpg"), quality=95)
        return f"{nome_base}_texto.jpg"
    except Exception as e:
        print(f"❌ Erro em manipulação 1 para {nome_base}: {e}")
        return None

def aplicar_manipulacao_2(imagem, nome_base):
    """Manipulação: Alterar cores (saturação, brilho)"""
    try:
        img = imagem.copy()
        img = corrigir_imagem(img)
        
        # Alterar saturação
        enhancer = ImageEnhance.Color(img)
        img = enhancer.enhance(random.uniform(1.3, 2.0))
        
        # Alterar brilho
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(random.uniform(0.8, 1.2))
        
        # Alterar contraste
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(random.uniform(1.1, 1.5))
        
        img.save(os.path.join(MANIPULATED_IMAGES_PATH, f"{nome_base}_cores.jpg"), quality=95)
        return f"{nome_base}_cores.jpg"
    except Exception as e:
        print(f"❌ Erro em manipulação 2 para {nome_base}: {e}")
        return None

def aplicar_manipulacao_3(imagem, nome_base):
    """Manipulação: Adicionar ruído e compressão"""
    try:
        img = imagem.copy()
        img = corrigir_imagem(img)
        
        # Converter para array numpy para adicionar ruído
        img_array = np.array(img)
        
        # Adicionar ruído aleatório mais suave
        noise = np.random.randint(-25, 25, img_array.shape, dtype=np.int32)
        img_array = img_array + noise
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)
        
        img = Image.fromarray(img_array)
        
        # Adicionar blur leve
        img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
        
        # Salvar com qualidade baixa para simular compressão
        img.save(os.path.join(MANIPULATED_IMAGES_PATH, f"{nome_base}_ruido.jpg"), 
                quality=random.randint(40, 70))
        return f"{nome_base}_ruido.jpg"
    except Exception as e:
        print(f"❌ Erro em manipulação 3 para {nome_base}: {e}")
        return None

def aplicar_manipulacao_4(imagem, nome_base):
    """Manipulação: Recortar parte da imagem"""
    try:
        img = imagem.copy()
        img = corrigir_imagem(img)
        width, height = img.size
        
        # Verificar tamanho mínimo
        if not verificar_tamanho_minimo(img, 100):
            # Se imagem muito pequena, usar método alternativo
            return aplicar_manipulacao_alternativa(img, nome_base, "recorte")
        
        # Recortar uma parte aleatória (80-95% da imagem original)
        crop_ratio = random.uniform(0.8, 0.95)
        crop_width = int(width * crop_ratio)
        crop_height = int(height * crop_ratio)
        
        # Garantir que o recorte não seja maior que a imagem
        crop_width = min(crop_width, width)
        crop_height = min(crop_height, height)
        
        left = random.randint(0, max(1, width - crop_width))
        top = random.randint(0, max(1, height - crop_height))
        
        img_cropped = img.crop((left, top, left + crop_width, top + crop_height))
        
        # Redimensionar de volta ao tamanho original
        img_resized = img_cropped.resize((width, height), Image.Resampling.LANCZOS)
        
        img_resized.save(os.path.join(MANIPULATED_IMAGES_PATH, f"{nome_base}_recorte.jpg"), quality=95)
        return f"{nome_base}_recorte.jpg"
    except Exception as e:
        print(f"❌ Erro em manipulação 4 para {nome_base}: {e}")
        return None

def aplicar_manipulacao_5(imagem, nome_base):
    """Manipulação: Distorção e rotação"""
    try:
        img = imagem.copy()
        img = corrigir_imagem(img)
        width, height = img.size
        
        # Verificar tamanho mínimo
        if not verificar_tamanho_minimo(img, 100):
            return aplicar_manipulacao_alternativa(img, nome_base, "distorcao")
        
        # Rotação leve
        angle = random.uniform(-8, 8)
        img_rotated = img.rotate(angle, expand=False, fillcolor='white')
        
        # Aplicar distorção de perspectiva simples
        if width > 100 and height > 100:
            # Distorção leve nas bordas
            distortion = random.uniform(0.9, 1.1)
            
            # Pontos para transformação (distorção leve)
            left_top = (random.randint(0, int(width * 0.1)), random.randint(0, int(height * 0.1)))
            right_top = (random.randint(int(width * 0.9), width), random.randint(0, int(height * 0.1)))
            right_bottom = (random.randint(int(width * 0.9), width), random.randint(int(height * 0.9), height))
            left_bottom = (random.randint(0, int(width * 0.1)), random.randint(int(height * 0.9), height))
            
            # Aplicar transformação
            img = img_rotated.transform(
                (width, height), 
                Image.Transform.QUAD, 
                [left_top[0], left_top[1], 
                 right_top[0], right_top[1],
                 right_bottom[0], right_bottom[1],
                 left_bottom[0], left_bottom[1]]
            )
        else:
            img = img_rotated
        
        img.save(os.path.join(MANIPULATED_IMAGES_PATH, f"{nome_base}_distorcao.jpg"), quality=95)
        return f"{nome_base}_distorcao.jpg"
    except Exception as e:
        print(f"❌ Erro em manipulação 5 para {nome_base}: {e}")
        return None

def aplicar_manipulacao_alternativa(imagem, nome_base, tipo):
    """Manipulação alternativa para imagens problemáticas"""
    try:
        img = imagem.copy()
        img = corrigir_imagem(img)
        
        # Aplicar filtro simples
        if tipo == "recorte":
            # Para imagens pequenas, apenas aplicar um filtro
            img = img.filter(ImageFilter.EDGE_ENHANCE)
        else:
            # Para outros casos, aplicar emboss
            img = img.filter(ImageFilter.EMBOSS)
        
        img.save(os.path.join(MANIPULATED_IMAGES_PATH, f"{nome_base}_{tipo}_alt.jpg"), quality=95)
        return f"{nome_base}_{tipo}_alt.jpg"
    except Exception as e:
        print(f"❌ Erro em manipulação alternativa para {nome_base}: {e}")
        return None

# Textos aleatórios para adicionar
TEXTOS_FALSOS = [
    "VOCÊ NÃO VAI ACREDITAR NISSO!",
    "COMPARTILHE ANTES QUE REMOVAM!",
    "ISSO É UM VÍRUS?",
    "CLIQUE AQUI PARA SABER!",
    "URGENTE: DIVULGUE ISSO!",
    "95% DAS PESSOAS NÃO SABEM DISSO",
    "PERIGO: ISSO PODE TE AFETAR",
    "ALERTA: INFORMAÇÃO CONFIÁVEL",
    "Vazamento: Informação secreta",
    "ATENÇÃO: Leia antes que delete"
]

def criar_imagens_manipuladas():
    """Cria 5 versões manipuladas para cada imagem original"""
    
    # Listar imagens originais
    imagens_originais = [f for f in os.listdir(ORIGINAL_IMAGES_PATH) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    print(f"📸 Encontradas {len(imagens_originais)} imagens originais")
    
    manipuladas_criadas = []
    imagens_processadas = 0
    
    for i, img_name in enumerate(imagens_originais):
        if i >= 300:  # Limitar para teste
            break
            
        try:
            img_path = os.path.join(ORIGINAL_IMAGES_PATH, img_name)
            img = Image.open(img_path)
            
            # Corrigir imagem antes de processar
            img_corrigida = corrigir_imagem(img)
            
            nome_base = os.path.splitext(img_name)[0]
            
            # Aplicar as 5 manipulações
            resultados = []
            
            resultados.append(aplicar_manipulacao_1(img_corrigida, nome_base))
            resultados.append(aplicar_manipulacao_2(img_corrigida, nome_base))
            resultados.append(aplicar_manipulacao_3(img_corrigida, nome_base))
            resultados.append(aplicar_manipulacao_4(img_corrigida, nome_base))
            resultados.append(aplicar_manipulacao_5(img_corrigida, nome_base))
            
            # Filtrar resultados None
            resultados_validos = [r for r in resultados if r is not None]
            manipuladas_criadas.extend(resultados_validos)
            
            imagens_processadas += 1
            
            if imagens_processadas % 20 == 0:
                print(f"✅ Criadas manipulações para {imagens_processadas} imagens...")
                print(f"   📊 Sucesso: {len(resultados_validos)}/5 manipulações")
                
        except Exception as e:
            print(f"❌ Erro ao processar {img_name}: {e}")
            continue
    
    print(f"\n🎉 Criação concluída!")
    print(f"   📁 Imagens processadas: {imagens_processadas}")
    print(f"   🖼️ Manipulações criadas: {len(manipuladas_criadas)}")
    print(f"   📈 Taxa de sucesso: {len(manipuladas_criadas)/(imagens_processadas*5):.1%}")
    
    # Salvar lista de imagens manipuladas
    with open(os.path.join(MANIPULATED_IMAGES_PATH, "lista_manipuladas.txt"), 'w') as f:
        for img in manipuladas_criadas:
            f.write(f"{img}\n")
    
    return manipuladas_criadas

if __name__ == "__main__":
    print("🚀 Iniciando criação de imagens manipuladas CORRIGIDA...")
    manipuladas = criar_imagens_manipuladas()
    print(f"📁 Imagens manipuladas salvas em: {MANIPULATED_IMAGES_PATH}")