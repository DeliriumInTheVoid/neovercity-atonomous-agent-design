# Спільні ресурси для автоподорожей

- `maps/` містить локальні дорожні витяги OpenStreetMap. Для нового клону завантажте потрібний `.osm.pbf` і покладіть його як `maps/europe.osm.pbf` або задайте абсолютний шлях через `ORS_OSM_FILE`. [Витяги Geofabrik](https://download.geofabrik.de/europe/)
- [maps/borders](maps/borders/) містить полігони для України, Угорщини, Хорватії, Боснії і Герцеговини та Чорногорії й CSV-файли. Покриття полігонів обмежує визначення країн вздовж лінії маршруту.
- [searxng/settings.yml](searxng/settings.yml) вмикає видачу JSON. Обидва стеки читають секрет із локального `searxng/.env`.

Створіть секрет у PowerShell 7 з кореня курсу. Наявний файл можна використовувати для обох стеків.

```powershell
$secretFile = ".\common_car_road_trip\searxng\.env"
if (-not (Test-Path -LiteralPath $secretFile)) {
    $secret = [Convert]::ToHexString([System.Security.Cryptography.RandomNumberGenerator]::GetBytes(32))
    Set-Content -LiteralPath $secretFile -Value "SEARXNG_SECRET=$secret" -Encoding ascii
}
```

Кожне ДЗ має окремі контейнери й мережу. Графи ORS, конфігураційний каталог і кеш SearXNG зберігаються в `.runtime/` відповідного ДЗ. Конфігурацію ORS можна редагувати окремо для кожного ДЗ. [ДЗ 1](../hw1_react_agent/compose.yaml) · [ДЗ 2](../hw2_plan_and_execute/compose.yaml)
