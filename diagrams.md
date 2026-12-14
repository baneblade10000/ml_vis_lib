```mermaid
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#ffffff", "primaryTextColor": "#000000", "primaryBorderColor": "#000000", "lineColor": "#000000", "secondaryColor": "#ffffff", "tertiaryColor": "#ffffff", "clusterBkg": "#ffffff", "clusterBorder": "#000000", "fontFamily": "Times New Roman, serif", "fontSize": "16px"}}}%%
flowchart TD
    U([Пользователь])
    H[Веб-сервер<br/>статические файлы]

    subgraph BR[Браузер]
        direction TB
        SPA[Одностраничное приложение<br/>React, TypeScript]

        subgraph CV[Библиотека компонентов]
            direction LR
            CORE[Ядро<br/>TypeScript]
            REACT[Компоненты<br/>React]
        end

        IF[Автономные страницы<br/>iframe]
        W[Фоновый поток<br/>обучение]
        WASM[Движок<br/>Rust / WebAssembly]
    end

    U --> H
    H -->|файлы| SPA
    SPA -->|маршрут| REACT
    REACT --> CORE
    SPA -->|postMessage| IF
    REACT -->|команды| W
    IF --> WASM
    W -->|вызовы| WASM
    WASM -.->|снимки состояния| SPA
```

```mermaid
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#ffffff", "primaryTextColor": "#000000", "primaryBorderColor": "#000000", "lineColor": "#000000", "secondaryColor": "#ffffff", "tertiaryColor": "#ffffff", "clusterBkg": "#ffffff", "clusterBorder": "#000000", "fontFamily": "Times New Roman, serif", "fontSize": "16px"}}}%%
flowchart LR
    U([Пользователь])

    subgraph B[Браузер]
        direction TB
        C[Каталог]
        R[Компоненты React]
        K[Ядро TypeScript]
        W[Фоновый поток]
        E[Движок WebAssembly]
        P[Автономная страница]
    end

    S[Веб-сервер]

    U --> C
    C -->|маршрут| R
    C -->|iframe| P
    R --> K
    R -->|команды| W
    W --> E
    P --> E
    S -.-> B
```

```mermaid
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#ffffff", "primaryTextColor": "#000000", "primaryBorderColor": "#000000", "lineColor": "#000000", "actorBkg": "#ffffff", "actorBorder": "#000000", "actorTextColor": "#000000", "signalColor": "#000000", "signalTextColor": "#000000", "labelBoxBkgColor": "#ffffff", "labelBoxBorderColor": "#000000", "labelTextColor": "#000000", "loopTextColor": "#000000", "noteBkgColor": "#ffffff", "noteBorderColor": "#000000", "fontFamily": "Times New Roman, serif", "fontSize": "16px"}}}%%
sequenceDiagram
    actor U as Пользователь
    participant I as Интерфейс
    participant W as Фоновый поток
    participant E as Движок (WebAssembly)

    U->>I: открытие визуализации
    I->>W: инициализация
    W->>E: создание движка
    W-->>I: снимок состояния

    U->>I: запуск обучения

    loop такт, 50 мс
        W->>E: N шагов обучения
        W-->>I: снимок состояния
    end

    U->>I: пауза, шаг, сброс
    I->>W: команда
    W-->>I: снимок состояния
```

```mermaid
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#ffffff", "primaryTextColor": "#000000", "primaryBorderColor": "#000000", "lineColor": "#000000", "actorBkg": "#ffffff", "actorBorder": "#000000", "actorTextColor": "#000000", "signalColor": "#000000", "signalTextColor": "#000000", "labelBoxBkgColor": "#ffffff", "labelBoxBorderColor": "#000000", "labelTextColor": "#000000", "loopTextColor": "#000000", "noteBkgColor": "#ffffff", "noteBorderColor": "#000000", "fontFamily": "Times New Roman, serif", "fontSize": "16px"}}}%%
sequenceDiagram
    actor U as Пользователь
    participant C as Каталог
    participant P as Страница (iframe)

    U->>C: открытие визуализации
    C->>P: загрузка
    P-->>C: заголовок, вкладки

    U->>C: выбор вкладки
    C->>P: переключение вкладки

    P-->>C: смена заголовка, вкладки
```
