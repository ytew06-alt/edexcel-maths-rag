const form = document.getElementById("search-form");
const input = document.getElementById("query");
const button = document.getElementById("submit");
const status = document.getElementById("status");
const answerBox = document.getElementById("answer");
const sourcesBox = document.getElementById("sources");

form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = input.value.trim();
    if (!query) { return; }

    button.disabled = true;
    input.disabled = true;
    input.blur();
    status.textContent = "Searching...";
    status.className = "status loading";
    answerBox.replaceChildren();
    sourcesBox.replaceChildren();

    try {
        const res = await fetch("/api/search", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ query: query, k: 5 })
        });
        if (!res.ok) { throw new Error("Server returned " + res.status); }
        const data = await res.json();
        render(data);

        status.textContent = "";
        status.className = "status";

        if (!data.refused && data.sources.length > 0) {
            // fetch summary asynchronously in the background so questions render first
            const ids = data.sources.map(s => s.chunk_id);

            fetch('/api/summarise', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query: query, chunk_ids: ids })
            })
            .then(r => r.json())
            .then(d => {
                if (d.answer) {
                    const el = document.createElement('div');
                    el.className = 'answer-text';
                    el.style.marginBottom = '20px';
                    el.style.padding = '15px';
                    el.style.backgroundColor = '#f8f9fa';
                    el.style.borderLeft = '4px solid #007bff';
                    el.textContent = d.answer;
                    answerBox.prepend(el);
                }
            })
            .catch(() => {});
        }
    } catch (err) {
        status.textContent = "Something went wrong: " + err.message;
        status.className = "status error";
    } finally {
        button.disabled = false;
        input.disabled = false;
        document.querySelectorAll('.example').forEach(el => el.disabled = false);
        input.focus();
    }
});

function render(data) {
    if (data.refused) {
        const box = document.createElement("div");
        box.className = "refusal";
        const msg = document.createElement("p");
        msg.textContent = data.answer;
        box.appendChild(msg);
        answerBox.appendChild(box);
        return;
    }

    if (data.answer) {
        const answer = document.createElement("div");
        answer.className = "answer-text";
        answer.textContent = data.answer;
        answerBox.appendChild(answer);
    }

    if (Object.keys(data.filters_applied || {}).length > 0) {
        const chips = document.createElement("div");
        chips.className = "chips";
        for (const [key, value] of Object.entries(data.filters_applied)) {
            const chip = document.createElement("span");
            chip.className = "chip";
            chip.textContent = key + ": " + value;
            chips.appendChild(chip);
        }
        answerBox.appendChild(chips);
    }

    const heading = document.createElement('h2');
    heading.textContent = 'Sources (' + data.sources.length + ')';
    sourcesBox.appendChild(heading);

    data.sources.forEach((source) => {
        sourcesBox.appendChild(buildSourceCard(source));
    });
}

function buildSourceCard(source) {
    const details = document.createElement('details');
    details.className = 'source';

    const summary = document.createElement('summary');

    const title = document.createElement('span');
    title.className = 'source-title';
    title.textContent = 'June ' + source.year + '  ·  Q' + source.question_number;

    const meta = document.createElement('span');
    meta.className = 'source-meta';
    meta.textContent = source.marks + ' marks  ·  p.' + source.page +
                       '  ·  relevance ' + source.relevance;

    summary.appendChild(title);
    summary.appendChild(meta);
    details.appendChild(summary);

    const body = document.createElement('div');
    body.className = 'source-body';

    body.appendChild(sectionLabel('Question'));
    if (source.image_path) {
        body.appendChild(questionImage(source.image_path,
            'June ' + source.year + ' Question ' + source.question_number));
    } else {
        const missing = document.createElement('p');
        missing.className = 'no-ms';
        missing.textContent = 'Question image unavailable.';
        body.appendChild(missing);
    }

    body.appendChild(sectionLabel('Mark scheme'));
    if (source.mark_scheme_image) {
        body.appendChild(questionImage(source.mark_scheme_image,
            'Mark scheme for Question ' + source.question_number));
    } else {
        const none = document.createElement('p');
        none.className = 'no-ms';
        none.textContent = 'No mark scheme found for this question.';
        body.appendChild(none);
    }

    details.appendChild(body);
    return details;
}

function sectionLabel(text) {
    const label = document.createElement('div');
    label.className = 'section-label';
    label.textContent = text;
    return label;
}

function codeBlock(text) {
    const wrapper = document.createElement('div');
    wrapper.className = 'code-wrapper';

    const pre = document.createElement('pre');
    pre.textContent = text;
    wrapper.appendChild(pre);

    const copy = document.createElement('button');
    copy.className = 'copy';
    copy.type = 'button';
    copy.textContent = 'Copy';
    copy.addEventListener('click', () => {
        navigator.clipboard.writeText(text).then(() => {
            copy.textContent = 'Copied';
            setTimeout(() => { copy.textContent = 'Copy'; }, 1200);
        });
    });
    wrapper.appendChild(copy);

    return wrapper;
}

document.querySelectorAll('.example').forEach((el) => {
    el.addEventListener('click', () => {
        input.value = el.textContent;
        form.requestSubmit();
    });
});

function questionImage(src, alt) {
    const wrapper = document.createElement('div');
    wrapper.className = 'image-wrapper';

    const img = document.createElement('img');
    img.className = 'question-image';
    img.src = src;
    img.alt = alt;
    img.loading = 'lazy';
    wrapper.appendChild(img);

    const open = document.createElement('a');
    open.className = 'copy';
    open.href = src;
    open.target = '_blank';
    open.rel = 'noopener';
    open.textContent = 'Open';
    wrapper.appendChild(open);

    return wrapper;
}
