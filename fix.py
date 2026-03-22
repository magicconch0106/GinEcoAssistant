import glob
for f in glob.glob('m:/academic_agent/projects/GinEcoAssistant/**/*.py', recursive=True):
    with open(f, 'r', encoding='utf-8') as file:
        content = file.read()
    if 'PyQt5' in content:
        with open(f, 'w', encoding='utf-8') as file:
            file.write(content.replace('PyQt5', 'PyQt5'))
            
with open('m:/academic_agent/projects/GinEcoAssistant/requirements.txt', 'r', encoding='utf-8') as file:
    content = file.read()
with open('m:/academic_agent/projects/GinEcoAssistant/requirements.txt', 'w', encoding='utf-8') as file:
    file.write(content.replace('PyQt5==6.6.1\n', 'PyQt5\n'))
