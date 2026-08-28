
const form=document.getElementById("search-form"); //waits for user to press enter and is wrapped around search bar
const input = document.getElementById("query");//reads the user input
const button=document.getElementById("submit"); //the physical button that gets disabled to click once clicked
const status=document.getElementById("status"); //tells the user curretn staus like loading etc
const answerBox=document.getElementById("answer"); //AIs answer is put here
const sourcesBox=document.getElementById("sources");// injects the 5 pdf source cards containg question and mark scheme

//waits for enter, prevents from reloading, async means dont freeze the webpage while this is happening
form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const query= input.value.trim();
    if(!query){return;}

    button.disabled=true;
    input.disabled=true; //no input allowed once search is happeniong
    input.blur(); //removes the cursor
    status.textContent="Searching...";
    status.className="status loading";
    //these two remove the previous answers in the boxes so they are emoty
    answerBox.replaceChildren();
    sourcesBox.replaceChildren();
    //sending text to fastAPI backend
    try{
        const res=await fetch("/api/search", {
            method: "POST",
            headers: {"Content-Type" : "application/json"},
            //stringify turns javascript variables into JSON package,we are sendinf query text and asking for 5 source chunks
            body: JSON.stringify({query:query,k :5})
        });
        //if pyhton crashes throw an error
        if(!res.ok) { throw new Error("Server returned " + res.status);}
        //res.json takes JSON text answer that python sent back and packed it inot a JS dictionary data
        const data=await res.json();
        // a seperate function declareed below which draws the html
        render(data);

        status.textContent="";
        status.className="status";

        //if python crashes it prints error
    } catch(err){
        status.textContent="Something went wrong: " + err.message;
        status.className="status error";
        //after process finishes fail or not the button can now be pressed
    } finally{
        button.disabled= false;
        input.disabled=false;
        document.querySelectorAll('.example').forEach(el => el.disabled = false);
        input.focus();
    }
});

function render(data){
    //refused means if the query isnt to do with past papers
    if(data.refused){
        const box= document.createElement("div");
        box.className="refusal";
        const msg=document.createElement("p");
        msg.textContent=data.answer;
        box.appendChild(msg);
        answerBox.appendChild(box);
        return;
    }
    //we already have answer box however create a seperate div for the answer text
    //theres a seperate div inside for the filters
    //can apply seperate css styling to them

    const answer = document.createElement("div");
    answer.className="answer-text";
    answer.textContent=data.answer;
    answerBox.appendChild(answer);

//extracts all tke keys from the object into the array
if(Object.keys(data.filters_applied || {}).length>0){
    //container for the individual filter tags
    const chips=document.createElement("div");
    chips.className="chips";
    //takes the object entires like [year: 2023,topic:math] etc into [[year,2023],[topic,math]]
    for(const [key,value] of Object.entries(data.filters_applied)){
        //span is an inline element for each filter
        const chip=document.createElement("span");
        chip.className="chip";
        chip.textContent=key + ": " + value;
        chips.appendChild(chip);
    }
    answerBox.appendChild(chips);
}

const heading = document.createElement('h2');
heading.textContent = 'Sources (' + data.sources.length + ')';
sourcesBox.appendChild(heading);

//source means the qp
//we print the top 5 qps
data.sources.forEach((source) => {
    sourcesBox.appendChild(buildSourceCard(source));


});

}
function buildSourceCard(source){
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
  if(source.image_path){
    const img=document.createElement('img')
    img.className='question_image';
    img_src=source.image_path
    img.alt= 'June ' + source.year + ' Question ' + source.question_number;
    //means image doesnt load until we scrol into view
    img.loading=lazy;
    body.appendChild(img);
  }
  else{
  body.appendChild(codeBlock(source.question_text));
  }

  if (source.mark_scheme) {
    body.appendChild(sectionLabel('Mark scheme'));
    body.appendChild(codeBlock(source.mark_scheme));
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


