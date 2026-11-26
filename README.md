# 🤖 Agentic Robot Arm

EN | [UA](#-агентивна-роборука)

A robot arm controlled by an AI agent. You write a command in plain language (Ukrainian, English or any other), and the arm decides on its own how to carry it out. No movement is pre-programmed.

Inspired by Google DeepMind, the project was built for about £140.

[![Watch the demo on YouTube](https://img.youtube.com/vi/Tfkw0eGHkdg/hqdefault.jpg)](https://youtu.be/Tfkw0eGHkdg)

## What it can do

- Wave hello on request: "Помахай мені рукою в якості привітання"
- Build a word from letter cubes scattered on the table
- Play tic-tac-toe against a human, fully autonomously
- Push, drag, pick and place objects and point at them
- And anything else you ask it to do within its workspace

## How it works

```
Camera → Scene + Plan (LLM) → Safety check → Act → Verify → next step
```

1. A smartphone camera takes a photo of the A4 workspace.
2. A multimodal LLM describes the scene and proposes the next action in JSON.
3. Local code validates the action: schemas, coordinate limits, height and reach limits, the arm's kinematic limits and more.
4. Only a safe action is turned into G-code and sent to the arm.
5. After the move the camera takes a new photo, and the agent checks whether the goal is reached. The cycle repeats until the goal is reached.

Core principle: the model proposes, the code decides. Potentially unsafe or incomplete actions are rejected locally, so the arm does only what it was asked to do, within the limits set in the code, safely both for the person nearby and for itself.

## Hardware

- Freenove robot arm (open-source) with Raspberry Pi connected to the motor driver board
- Any smartphone as a camera
- A laptop running the agent
- An A4 sheet with ArUco markers in the corners ([marker generator](https://chev.me/arucogen/))

## Quick start

```bash
pip install opencv-contrib-python numpy openai pydantic
export AI_API_KEY=your_openrouter_key
export RASPBERRY_IP=192.168.1.100   # IP of your Raspberry Pi
python agent.py
```

If the robot is not reachable, the program starts in simulation mode.

Main settings (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `AI_API_KEY` | none | OpenRouter API key (required) |
| `AI_MODEL` | `google/gemini-3-flash-preview` | Multimodal model |
| `RASPBERRY_IP` / `PORT` | your Raspberry Pi IP / `5000` | Robot server address |
| `CAMERA_INDEX` | `0` | Camera number |
| `CALIBRATION_MODE` | `manual` | `m` manual clicks, `a` ArUco, `c` ArUco with manual fallback |

Works on macOS and Linux (uses `termios`).

## Known limitations

- 1-2 cm error when the camera looks at the table at an angle
- Mechanical limits of the arm
- Possible model hallucinations (that is why every action is validated)
- Large models are too slow to run directly on a Raspberry Pi, so the agent calls a cloud model

## About

Presented at the open lecture "Robotics: basics and a practical case" at the ЕКІР ІТС department, Igor Sikorsky Kyiv Polytechnic Institute, November 2026.

## Disclaimer

This is a research prototype. You use it at your own risk. The owner of this code is not responsible for any consequences of its use. Never leave the robot arm unattended.

## License

MIT, see [LICENSE](LICENSE).

---

# 🤖 Агентивна роборука

[EN](#-agentic-robot-arm) | UA

Роборука, якою керує ШІ-агент. Ви пишете команду звичайною мовою (українською, англійською чи будь-якою іншою), а роборука сама вирішує, як її виконати. Жоден рух не запрограмований заздалегідь.

Натхненний розробками Google DeepMind, проєкт зібрано з бюджетом приблизно £140.

[![Дивитися демо на YouTube](https://img.youtube.com/vi/lzi9siXJIns/hqdefault.jpg)](https://youtu.be/lzi9siXJIns)

## Що вміє

- Помахати рукою на прохання: «Помахай мені рукою в якості привітання»
- Скласти слово з кубиків із літерами, розкиданих на столі
- Повністю автономно зіграти з людиною в хрестики-нулики
- Штовхати, перетягувати, брати й переставляти предмети та вказувати на них
- І будь-що інше, про що попросите, у межах робочої зони

## Як це працює

```
Камера → Сцена + План (LLM) → Перевірка безпеки → Дія → Перевірка результату → наступний крок
```

1. Камера смартфона фотографує робочу зону на аркуші А4.
2. Мультимодальна LLM описує сцену й пропонує наступну дію у форматі JSON.
3. Локальний код перевіряє дію: схеми, межі координат, висоти та досяжності, обмеження кінематики роборуки тощо.
4. Лише безпечна дія перетворюється на G-code і йде на роборуку.
5. Після руху камера робить нове фото, і агент перевіряє, чи досягнуто мети. Цикл повторюється, доки мету не буде досягнуто.

Головний принцип: модель пропонує, код вирішує. Потенційно небезпечні чи неповні дії відхиляються локально, тому роборука робить лише те, про що її попросили, у межах обмежень, встановлених у коді, безпечно як для людини поруч, так і для самої себе.

## Обладнання

- Open-source роборука Freenove з Raspberry Pi, підключеним до плати керування моторами
- Будь-який смартфон у ролі камери
- Ноутбук, на якому працює агент
- Аркуш А4 з ArUco-маркерами по кутах ([генератор маркерів](https://chev.me/arucogen/))

## Швидкий старт

```bash
pip install opencv-contrib-python numpy openai pydantic
export AI_API_KEY=ваш_ключ_openrouter
export RASPBERRY_IP=192.168.1.100   # IP вашого Raspberry Pi
python agent.py
```

Якщо роборука недоступна, програма запускається в режимі симуляції.

Основні налаштування (змінні середовища):

| Змінна | За замовчуванням | Що означає |
|---|---|---|
| `AI_API_KEY` | немає | Ключ OpenRouter (обов'язково) |
| `AI_MODEL` | `google/gemini-3-flash-preview` | Мультимодальна модель |
| `RASPBERRY_IP` / `PORT` | IP вашого Raspberry Pi / `5000` | Адреса сервера роборуки |
| `CAMERA_INDEX` | `0` | Номер камери |
| `CALIBRATION_MODE` | `manual` | `m` ручні кліки, `a` ArUco, `c` ArUco з ручним запасним варіантом |

Працює на macOS і Linux (використовує `termios`).

## Відомі обмеження

- Похибка 1-2 см, коли камера дивиться на стіл під кутом
- Обмеження механіки
- Можливі галюцинації моделі (саме тому кожну дію перевіряє код)
- Великі моделі занадто повільні для запуску безпосередньо на Raspberry Pi, тому агент звертається до хмарної моделі

## Про проєкт

Представлено на відкритій лекції «Робототехніка. Основи та практичний кейс» на кафедрі ЕКІР ІТС КПІ ім. Ігоря Сікорського, листопад 2026.

## Застереження

Це дослідницький прототип. Ви використовуєте його на власний ризик. Власник цього коду не несе відповідальності за будь-які наслідки його використання. Ніколи не залишайте роборуку без нагляду.

## Ліцензія

MIT, дивіться [LICENSE](LICENSE).
