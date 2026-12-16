**ФИО:** Мартынова Анна Михайловна

## Источник
Датасет Дзена (архив `zen_dataset.tar.gz`).
Ссылка: https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0

## Состав архива
- `user_ratings.gz` — словари `trainRatings` и `testRatings`
  (ключ — `item_id`, значение — оценка 0/1) по пользователям.
- `item_meta.gz` — метаданные объектов (текст, заголовок и т.п.).

## Подготовка данных

```bash
mkdir -p data/raw
# положить скачанный архив в data/raw/
tar -xzf data/raw/zen_dataset.tar.gz -C data/raw/
# при необходимости распакуйте вложенные .gz:
gunzip data/raw/*.gz